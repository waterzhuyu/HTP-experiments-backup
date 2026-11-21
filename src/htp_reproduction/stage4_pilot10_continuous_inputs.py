"""Load calibrated continuous trajectory inputs and replace only authenticated RQ slots."""

import math

import numpy as np
import torch

from .stage2_codec import SIZES
from .stage2_pilot10_model_source import owned
from .stage2_sft_core import CONFIG, answer_loss_from_hidden
from .stage4_pilot10_train_stream import ALL_TASKS
from .stage3_e5_pilot10_training import code_paths, verify_code
from . import stage4_pilot10_continuous_features as export
from . import stage4_pilot10_continuous_layout as layout
from .stage4_pilot10_token_initialization import token_ids


def mmap(root, name, hashes, evidence):
    path = root / name
    if path.resolve() != path:
        raise ValueError('Continuous input tensors must remain in the certified directory')
    evidence.check(path, hashes[name])
    return np.load(path, allow_pickle=False, mmap_mode='r')


def row_indices(root, record, evidence):
    ids = mmap(root, 'trip_ids.npy', record['output_sha256'], evidence)
    offsets = mmap(root, 'offsets.npy', record['output_sha256'], evidence)
    if (ids.shape != (record['rows'],) or ids.dtype != np.dtype('<i8') or np.any(np.diff(ids) <= 0)
            or offsets.shape != (len(ids) + 1,) or offsets.dtype != np.dtype('<i8')
            or offsets[0] != 0 or np.any(np.diff(offsets) < 0)):
        raise ValueError('Exact canonical trip offsets required')
    return ids, offsets


def locate(ids, offsets, trip):
    index = int(np.searchsorted(ids, trip))
    if index >= len(ids) or ids[index] != trip:
        raise ValueError('No certified continuous observation for this request')
    return slice(int(offsets[index]), int(offsets[index + 1]))


class ContinuousInputs:
    def __init__(self, plan, plan_sha, features, feature_sha, split, evidence, *, engineering=False):
        self.plan, self.features_root = owned(plan), owned(features)
        self.proof = self._proof(self.plan, plan_sha, layout.KIND, layout.__file__, evidence)
        frozen = self._proof(self.features_root, feature_sha, export.KIND, export.__file__, evidence)
        p = self.proof
        if (frozen.get('mode') != ('engineering' if engineering else 'full')
                or frozen['packet_sha256'] != p['train_packet_sha256']
                or frozen['city'] != p['city'] or frozen['variant'] != p['variant']
                or frozen['count'] != p['counts'] or split not in ('train', 'validation')):
            raise ValueError('Feature and position caches must represent the same frozen H4 corpus')
        vocabulary_path = owned(p['train_packet']) / 'shared_vocabulary.json'
        evidence.check(vocabulary_path, p['source_sha256'][str(vocabulary_path)])
        vocab = evidence.record(vocabulary_path)
        self.token_starts = token_ids(vocab)[0] + np.cumsum((0, *SIZES[:-1]))
        self.projection = torch.from_numpy(mmap(self.plan, 'projection.npy', {
            'projection.npy': p['projection_sha256']}, evidence).copy())
        if (list(self.projection.shape) != p['projection_shape'] or self.projection.shape[:2] != (4, export.WIDTH)
                or self.projection.dtype != torch.float32 or not torch.isfinite(self.projection).all()):
            raise ValueError('Certified 4-slot FP32 projection required')
        self.scales, self.views, self.tasks = {}, {}, {}
        for view, spec in frozen['views'].items():
            manifest = owned(spec['certified_discrete_run']) / 'run.json'
            if frozen['source_sha256'][str(manifest)] != p['source_sha256'][str(manifest)]:
                raise ValueError('Features and prompts must replay the same observed discrete codes')
            norm = spec['train']['train_latent_rms_l2']
            if not math.isfinite(norm) or norm <= 0:
                raise ValueError('A finite positive TRAIN latent scaling reference is required')
            self.scales[view] = p['projection_target_l2'] / norm
            root = self.features_root / view / split
            meta = spec[split]
            ids, offsets = row_indices(root, meta, evidence)
            codes = mmap(root, 'codes.npy', meta['output_sha256'], evidence)
            z = mmap(root, 'latents.npy', meta['output_sha256'], evidence)
            if (offsets[-1] != meta['tuples'] or codes.shape != (meta['tuples'], 4) or codes.dtype != np.uint8
                    or z.shape != (meta['tuples'], export.WIDTH) or z.dtype != np.dtype('<f4')):
                raise ValueError('Frozen continuous feature/code support differs')
            self.views[view] = (ids, offsets, codes, z)
        for task, spec in p['splits'][split].items():
            root = self.plan / split / task
            ids, offsets = row_indices(root, spec, evidence)
            positions = mmap(root, 'positions.npy', spec['output_sha256'], evidence)
            if (offsets[-1] != spec['support_tuples'] or positions.shape != (offsets[-1], 4)
                    or positions.dtype != np.dtype('<i4') or spec['input_view'] != layout.VIEWS[task]):
                raise ValueError('Frozen continuous replacement position support differs')
            self.tasks[task] = (ids, offsets, positions)

    @staticmethod
    def _proof(path, digest, kind, module, evidence):
        manifest = path / 'run.json'
        evidence.check(manifest, digest)
        p = evidence.record(manifest)
        if (p.get('kind') != kind or p.get('status') != 'completed'
                or p.get('seed') != 42 or p.get('test_dispatch_allowed') is not False
                or p.get('validation_labels_read') is not False):
            raise ValueError('An authentic completed trajectory input cache is required')
        verify_code(p, evidence, paths=code_paths(module))
        return p

    def request(self, task, trip):
        if task not in self.tasks:
            return None
        ids, offsets, positions = self.tasks[task]
        planned = positions[locate(ids, offsets, trip)]
        view = layout.VIEWS[task]
        ids, offsets, codes, z = self.views[view]
        source = locate(ids, offsets, trip)
        latent = z[source]
        if len(planned) != len(latent):
            raise ValueError('Planned continuous positions and actual vector counts differ')
        return planned, codes[source], latent, self.scales[view]

    def embed(self, input_embeddings, ids, attention_mask, requests, *, left_pad):
        return self.embed_with_count(input_embeddings, ids, attention_mask, requests, left_pad=left_pad)[0]

    def embed_with_count(self, input_embeddings, ids, attention_mask, requests, *, left_pad):
        """Apply projection before the causal transformer; retain other tokens and masks."""
        if ids.ndim != 2 or tuple(ids.shape) != tuple(attention_mask.shape) or len(requests) != len(ids):
            raise ValueError('One bound request with a mask is required per model row')
        plain = input_embeddings(ids)
        if plain.shape[-1] != self.projection.shape[-1]:
            raise ValueError('Qwen embedding width differs from the continuous plan')
        original = ids.detach().cpu().numpy()
        mask = attention_mask.detach().cpu().numpy()
        lengths = mask.sum(axis=1)
        columns = np.arange(ids.shape[1])
        expected = (columns >= (ids.shape[1] - lengths[:, None]) if left_pad
                    else columns < lengths[:, None])
        if not np.array_equal(mask, expected):
            raise ValueError('Certified token offsets require contiguous padding on the declared side')
        indices, slots, vectors = [], [], []
        for i, ((task, trip, prefix), length) in enumerate(zip(requests, lengths, strict=True)):
            record = self.request(task, trip)
            if record is None:
                continue
            positions, codes, values, scale = record
            if not len(positions):
                continue
            if not 0 < prefix <= length or int(positions.max()) >= prefix or int(positions.min()) < 0:
                raise ValueError('Continuous values may replace only observed prompt tokens')
            shift = ids.shape[1] - length if left_pad else 0
            absolute = positions + shift
            if not np.array_equal(original[i, absolute] - self.token_starts, codes):
                raise ValueError('Continuous vectors are assigned to the wrong tokens or padding positions')
            indices.append(np.full(absolute.size, i, dtype=np.int64))
            slots.append(absolute.reshape(-1))
            vectors.append(values * np.float32(scale))
        if not vectors:
            return plain, 0
        device = ids.device
        with torch.autocast(device.type, enabled=False):
            states = torch.from_numpy(np.concatenate(vectors)).to(device)
            self.projection = self.projection.to(device)
            table = self.projection
            values = torch.einsum('vw,awh->vah', states, table).reshape(-1, table.shape[-1]).to(plain.dtype)
        rows = torch.from_numpy(np.concatenate(indices)).to(device)
        columns = torch.from_numpy(np.concatenate(slots).astype(np.int64)).to(device)
        return plain.index_put((rows, columns), values), len(rows)


def matched_inputs(spec, packet_digest, validation_digest, split, evidence):
    expected = {'plan', 'plan_sha256', 'features', 'features_sha256'}
    if set(spec) != expected:
        raise ValueError('Need an exact pair of continuous feature and position manifests')
    bound = ContinuousInputs(spec['plan'], spec['plan_sha256'], spec['features'], spec['features_sha256'], split,
                             evidence)
    if (bound.proof['train_packet_sha256'] != packet_digest
            or (validation_digest is not None and bound.proof['val_packet_sha256'] != validation_digest)):
        raise ValueError('Continuous inputs are bound to another train or validation packet')
    return bound


def train_update(model, optimizer, scheduler, batch, collator, device, binder):
    """Run the same two-example microbatches and answer-only objective with an explicit input embedding."""
    target_tokens = batch.target_tokens
    examples = batch.examples
    model.train()
    optimizer.zero_grad(set_to_none=True)
    lr = optimizer.param_groups[0]['lr']
    micro = CONFIG['microbatch']
    total_loss = 0.
    slots = 0
    bare = model.get_base_model()
    for start in range(0, len(examples), micro):
        subset = examples[start:start + micro]
        tensor = {k: v.to(device) for k, v in collator(subset).items()}
        schedule = batch.schedule[start:start + micro].tolist()
        requests = [(ALL_TASKS[task], trip, sum(y == -100 for y in ex['labels']))
                    for (task, trip), ex in zip(schedule, subset, strict=True)]
        with torch.autocast(torch.device(device).type, dtype=torch.bfloat16, enabled=torch.device(device).type == 'cuda'):
            features, count = binder.embed_with_count(bare.get_input_embeddings(), tensor['input_ids'],
                                                      tensor['attention_mask'], requests, left_pad=False)
            hidden = bare.model(inputs_embeds=features, attention_mask=tensor['attention_mask'], use_cache=False,
                                return_dict=True).last_hidden_state
            loss = answer_loss_from_hidden(hidden, bare.lm_head, tensor['labels'], update_target_tokens=target_tokens)
        if not bool(torch.isfinite(loss)):
            raise ValueError('Nonfinite continuous-input answer loss')
        slots += count
        total_loss += float(loss.detach())
        loss.backward()
    trainable = [p for p in model.parameters() if p.requires_grad]
    norm = torch.nn.utils.clip_grad_norm_(trainable, CONFIG['max_grad_norm'], error_if_nonfinite=True)
    optimizer.step()
    scheduler.step()
    optimizer.zero_grad(set_to_none=True)
    if any(not torch.isfinite(p).all() for p in trainable):
        raise ValueError('Nonfinite continuous-input trainable parameter')
    return dict(loss=total_loss, supervised_tokens=target_tokens, samples=len(examples),
                microbatches=math.ceil(len(examples) / micro), learning_rate=lr, gradient_norm=float(norm),
                continuous_prompt_slots=slots)

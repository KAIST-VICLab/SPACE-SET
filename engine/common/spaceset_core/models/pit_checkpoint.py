"""Reconstruct optional PiT architecture settings from native checkpoint metadata."""

import copy


def optional_model_kwargs(metadata):
    """Reconstruct saved skip topology exactly, before allocating model tensors."""
    research = metadata.get('final_curriculum', {}).get('pit_research', {})
    backbone = metadata.get('reflow_backbone_config', {})
    if not isinstance(research, dict) or not isinstance(backbone, dict):
        raise ValueError('Invalid saved PiT research/backbone configuration')
    optional = {}
    cdiff_records = (backbone.get('pit_cdiff_rf_config'), metadata.get('pit_cdiff_rf'),
                     metadata.get('main150k_curriculum', {}).get('pit_cdiff_rf'))
    if any(value is not None for value in cdiff_records):
        from reflow_pit_cdiff import normalize_pit_cdiff_rf_config
        canonical = normalize_pit_cdiff_rf_config(cdiff_records[0])
        if canonical is None or any(value != canonical for value in cdiff_records):
            raise ValueError('Saved PiT C-Diff RF metadata and training contract disagree')
        optional['pit_cdiff_rf_config'] = canonical
    pixel_skip = backbone.get('sar_pixel_skip_config')
    recorded_pixel_skip = metadata.get('sar_pixel_skip')
    contract_pixel_skip = metadata.get('main150k_curriculum', {}).get('sar_pixel_skip')
    if any(value is not None for value in (pixel_skip, recorded_pixel_skip, contract_pixel_skip)):
        from reflow_sar_pixel_skip import normalize_sar_pixel_skip_config
        canonical = normalize_sar_pixel_skip_config(pixel_skip)
        if canonical is None or canonical != recorded_pixel_skip or canonical != contract_pixel_skip:
            raise ValueError('Saved SAR pixel skip metadata and training contract disagree')
        optional['sar_pixel_skip_config'] = canonical
    skip = research.get('long_skip', {})
    sar_repa = research.get('sar_repa', {})
    if not isinstance(skip, dict) or not isinstance(sar_repa, dict):
        raise ValueError('Invalid saved PiT optional-head configuration')
    if sar_repa.get('enabled', False) or backbone.get('sar_repa_config') or metadata.get('repa_alignment'):
        raise ValueError('This loader supports PiT checkpoints without extra SAR REPA/alignment heads')
    enabled = skip.get('enabled', False)
    if type(enabled) is not bool:
        raise ValueError('Saved long-skip enabled flag must be a boolean')
    config = backbone.get('long_skip_config')
    if not enabled:
        if config is not None:
            raise ValueError('Saved long-skip architecture disagrees with the disabled training contract')
        return optional
    if not isinstance(config, dict) or config.get('enabled') is not True:
        raise ValueError('Enabled long skips require their saved backbone configuration')
    count, depth = backbone.get('double_blocks'), backbone.get('depth')
    if type(count) is not int or type(depth) is not int or not 0 < count < depth:
        raise ValueError('Long skips require valid saved dual/single block counts')
    singles = depth - count
    # Historical tail_mirror checkpoints had explicit routing lists but no
    # layout field. Match the native PiT model's backward-compatible default.
    layout = config.get('layout', 'tail_mirror')
    if layout not in ('paired_midpoint', 'tail_mirror'):
        raise ValueError('Unsupported saved long-skip layout')
    if singles < count or layout == 'paired_midpoint' and singles != 2 * count:
        raise ValueError('Saved long-skip layout does not match the transformer depth')
    expected = {
        'enabled': True, 'type': 'concat_linear', 'separate_streams': True,
        'initialization': 'identity_current_zero_skip',
        'source_blocks': list(range(1, count + 1)),
        'target_blocks': (list(range(2 * count, 0, -2)) if layout == 'paired_midpoint'
                          else list(range(singles, singles - count, -1))),
    }
    if 'layout' in config:
        expected['layout'] = layout
    # Bool/int equality must not turn malformed routing indices into a match.
    if (config != expected or config.get('separate_streams') is not True
            or any(type(index) is not int for field in ('source_blocks', 'target_blocks')
                   for index in config.get(field, []))):
        raise ValueError('Saved long-skip projection routing differs from the declared layout')
    routing = ('dual_outputs_to_reversed_single_pair_midpoints' if layout == 'paired_midpoint'
               else 'dual_outputs_to_mirrored_last_single_inputs')
    if (skip.get('routing') != routing or skip.get('fusion') != 'separate_eo_sar_concat_linear'
            or skip.get('initialization') != expected['initialization']):
        raise ValueError('Saved long-skip architecture disagrees with the training contract')
    return {**optional, 'long_skip_config': copy.deepcopy(config)}

"""Deterministic image aggregate; teacher only scores alignment and dimensions."""
import math

POLICY = 'alignment-aes-equal-v1'
FORMULA = '(alignment + mean(applicable visual dimensions)) / 2'

def score_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 100:
        raise ValueError('Scores must be finite numbers within 0–100')
    return value

def aggregate_image(image):
    alignment = score_number(image['alignment']['score'])
    included, excluded = [], []
    for name, item in image['visual_dimensions'].items():
        if item['applicable']:
            score_number(item['score'])
            included.append(name)
        else:
            if item['score'] is not None:
                raise ValueError('Non-applicable dimensions must have null scores')
            excluded.append(name)
    if not included:
        raise ValueError('No applicable visual dimension; manual review required')
    aes = sum(image['visual_dimensions'][k]['score'] for k in included) / len(included)
    score = (alignment + aes) / 2
    issue_ids = list(dict.fromkeys(image['alignment']['issue_ids'] + [i for k in included for i in image['visual_dimensions'][k]['issue_ids']]))
    return {
        'alignment': alignment,
        'visual_dimensions': image['visual_dimensions'],
        'aesthetic_mean': aes,
        'applicable_dimensions': included,
        'excluded_dimensions': excluded,
        'overall_quality': {
            'score': score,
            'formula': FORMULA,
            'computed_by': 'program',
            'policy': POLICY,
            'reason_zh': f'适用的 {len(included)} 个视觉维度等权平均为 {aes:.2f}；整体分 = ({alignment:g} + {aes:.2f}) / 2 = {score:.2f}。N/A 不计入平均，计算保留原始精度。',
            'issue_ids': issue_ids,
        },
    }

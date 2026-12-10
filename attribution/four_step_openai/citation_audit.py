"""Read-only citation adapters. Preserve all original teacher records and scores."""
import json, re

def pointer(value, path):
    for part in path.lstrip('/').split('/') if path else []:
        part = part.replace('~1', '/').replace('~0', '~')
        value = value[int(part)] if isinstance(value, list) else value[part]
    return value

def string_leaves(value, path=''):
    if isinstance(value, str):
        yield path, value
    elif isinstance(value, dict):
        for key, child in value.items():
            key = str(key).replace('~', '~0').replace('/', '~1')
            yield from string_leaves(child, path+'/'+key)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from string_leaves(child, path+'/'+str(index))

def exact_quote(quote, value):
    strings = [value] if isinstance(value, str) else [json.dumps(value, ensure_ascii=False), json.dumps(value, ensure_ascii=False, separators=(',', ':'))]
    return bool(quote) and any(quote in s for s in strings)

def named_element_path(document, path):
    match = re.fullmatch(r'(?:\$\.)?(?:json\.)?compositional_deconstruction\.elements\[label=(.+)\]\.(\w+)', path)
    if not match: raise ValueError('Not a supported label path')
    label, field = match.groups()
    if len(label) >= 2 and label[0] == label[-1] and label[0] in ('"', "'"):
        label = label[1:-1]
    matches = [(i, e) for i, e in enumerate(document['compositional_deconstruction']['elements']) if e.get('label') == label]
    assert len(matches) == 1
    index, element = matches[0]
    return '/compositional_deconstruction/elements/'+str(index)+'/'+field, element[field]

def numeric_jsonpath(document, path):
    normalized=re.sub(r'^(?:\$\.)?(?:json\.)?', '', path)
    assert re.fullmatch(r'[A-Za-z_]\w*(?:\[\d+\])?(?:\.[A-Za-z_]\w*(?:\[\d+\])?)*', normalized)
    parts=re.findall(r'[A-Za-z_]\w*|\d+', normalized)
    canonical='/'+'/'.join(parts)
    return canonical,pointer(document,canonical)

def display_audit(result, source):
    adapted, unresolved = [], []
    for warning in result['provenance'].get('citation_warnings', []):
        step = warning['step']
        output = result['attribution'] if step == '04_attribution' else result['independent_outputs'][step]
        item = next(i for i in output.get('issues', output.get('events', [])) if i['id'] == warning['item_id'])
        evidence = item['evidence'][warning['evidence_index']]
        if (step in ('02_json', '04_attribution') and evidence['source'] == 'json'
                and re.search(r'(?<![A-Za-z0-9_])canvas_dimensions(?![A-Za-z0-9_])', evidence['pointer'])
                and exact_quote(evidence['quote'], source['canvas'])):
            adapted.append({**warning, 'verified_pointer': '/canvas_dimensions',
                'resolution': 'Exact canvas dimensions verified against the actual input envelope; original teacher path preserved.'})
            continue
        try:
            assert evidence['source'] == 'json' and evidence['pointer'].startswith('/json/')
            value = pointer({'json': source['json']}, evidence['pointer'])
            assert exact_quote(evidence['quote'], value)
            adapted.append({**warning, 'resolution': 'Exact quote verified against the JSON field of the actual input envelope; raw pointer preserved.'})
        except (AssertionError, KeyError, ValueError, IndexError, TypeError):
            try:
                assert evidence['source'] == 'json'
                path, value = named_element_path(source['json'], evidence['pointer'])
                assert exact_quote(evidence['quote'], value)
                adapted.append({**warning, 'verified_pointer': path,
                    'resolution': 'Named element resolved uniquely; verbatim quote verified. Original teacher path preserved.'})
                continue
            except (AssertionError, KeyError, ValueError, IndexError, TypeError):
                pass
            try:
                assert evidence['source'] == 'json'
                path, value = numeric_jsonpath(source['json'], evidence['pointer'])
                assert exact_quote(evidence['quote'], value)
                adapted.append({**warning, 'verified_pointer': path,
                    'resolution': 'Numeric JSONPath resolved exactly; verbatim quote verified. Original teacher path preserved.'})
                continue
            except (AssertionError, KeyError, ValueError, IndexError, TypeError):
                pass
            # A malformed JSONPath is recoverable only when the verbatim quote
            # occurs in exactly one actual JSON leaf. No fuzzy paraphrase matching.
            matches = [(path, text) for path, text in string_leaves(source['json'])
                       if evidence['source'] == 'json' and evidence['quote'] and evidence['quote'] in text]
            if len(matches) == 1:
                adapted.append({**warning, 'verified_pointer': matches[0][0],
                    'resolution': 'Unique verbatim quote located in the actual JSON; original teacher path preserved.'})
            else:
                unresolved.append(warning)
    return {'input_envelope_paths_verified': adapted, 'unresolved': unresolved, 'teacher_output_modified': False}

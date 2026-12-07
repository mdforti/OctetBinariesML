"""Fixed numeric applicability domains; no bounds learned from dataset rows."""
import numpy as np

POLICY = 'fixed_native_feature_domains_v1'
MIN_POSITIVE = 1e-5
MAX_ABS = 1e8
POSITIVE_FEATURES = frozenset({
    'Z_A (nuc_charge)', 'Z_B (nuc_charge)', 'period_A (unitless)', 'period_B (unitless)',
    'r_s_A', 'r_p_A', 'r_d_A', 'r_s_B', 'r_p_B', 'r_d_B', 'Val_elec_A', 'Val_elec_B'})

def declarations(mapping):
    result=[]
    for item in mapping:
        positive=item['feature'] in POSITIVE_FEATURES
        lower=MIN_POSITIVE if positive else -MAX_ABS
        result.append(dict(feature=item['feature'],sisso_name=item['sisso_name'],unit=item['unit'],
                           minimum=lower,maximum=MAX_ABS,positive_by_definition=positive,
                           native_domain=f'[{lower:g}; {MAX_ABS:g}]'))
    return result

def metadata_headers(domains):
    return [f"{d['sisso_name']} ({d['unit']}) | {d['native_domain']}" for d in domains]

def validate_values(domains,raw):
    raw=np.asarray(raw,dtype=float)
    if raw.ndim!=2 or raw.shape[1]!=len(domains) or not np.isfinite(raw).all():
        raise ValueError('Finite descriptor matrix matching declared features required')
    for j,d in enumerate(domains):
        if not ((raw[:,j]>=d['minimum'])&(raw[:,j]<=d['maximum'])).all():
            raise ValueError('Descriptor outside predeclared numeric applicability domain: '+d['feature'])
    return raw

"""Map saved feature columns to the paper notation."""
import re
def label(name):
    m=re.fullmatch(r'(Diff|Ratio)_RS_ZB_([ab])_(\d+)_(ave|min|max)',name)
    if m:
        op,k,n,agg=m.groups();agg='avg' if agg=='ave' else agg
        return rf'$({k}_{{{n}}})^{{\mathrm{{{agg}}}}}_{{'+(r'\Delta' if op=='Diff' else 'r')+'}$'
    rules={
        'IP_A (eV_IP)':r'$IP_A$','IP_B (eV_IP)':r'$IP_B$',
        'EA_A (eV_IP)':r'$EA_A$','EA_B (eV_IP)':r'$EA_B$',
        'E_HOMO_A (eV)':r'$E_{A}^{\mathrm{HOMO}}$','E_HOMO_B (eV)':r'$E_{B}^{\mathrm{HOMO}}$',
        'E_LUMO_A (eV)':r'$E_{A}^{\mathrm{LUMO}}$','E_LUMO_B (eV)':r'$E_{B}^{\mathrm{LUMO}}$',
        'EN_A':r'$EN_A$','EN_B':r'$EN_B$','Val_elec_A':r'$N_{v,A}$','Val_elec_B':r'$N_{v,B}$',
        'Z_A (nuc_charge)':r'$Z_A$','Z_B (nuc_charge)':r'$Z_B$',
        'r_pi':r'$r_{\pi}$','r_sigma':r'$r_{\sigma}$',
        'period_A (unitless)':r'$P_A$','period_B (unitless)':r'$P_B$'}
    if name in rules:return rules[name]
    m=re.fullmatch(r'r_([spd])_([AB])',name)
    return rf'$r_{{{m.group(2)}}}^{{{m.group(1)}}}$' if m else name.replace('_',' ')

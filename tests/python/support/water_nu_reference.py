from tm1.physical_models.nu_correlations import nu_from_Re, Pr_AIR

def nu_water_gyroid_yan6(Re, Pr):
    return 0.471 * Re ** 0.627 * Pr ** (1.0 / 3.0)

def nu_water_from_Re(tpms_type, Re, eps_f, L_mm, D_h_mm, Pr_water):
    return nu_from_Re(tpms_type, Re, eps_f, L_mm, D_h_mm) \
           * (Pr_water / Pr_AIR) ** (1/3)

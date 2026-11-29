"""Runtime Darcy-Forchheimer model queries and campaign labels."""

from tm1.model_configs.model_parameters import load_preparation_df_parameters

_resource = load_preparation_df_parameters()
CFD_CAMPAIGN = _resource['cfd_campaign']
CFD_SCOPE = _resource['cfd_scope']

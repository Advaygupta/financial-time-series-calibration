"""Fail-closed normal-workflow controls; no Block 0 empirical reader exists."""
from datetime import date


def check_access(dataset_type: str, requested_start: str, requested_end: str) -> None:
    """Validate a date request, permit synthetic data, deny all empirical access.

    Faculty authorization is a documented human decision, not a Boolean or env var.
    A future reviewed implementation may add authorization-record validation.
    Denying all empirical data now also covers lagged features spanning partitions.
    """
    start, end = date.fromisoformat(requested_start), date.fromisoformat(requested_end)
    if start > end:
        raise ValueError('Requested coverage is reversed')
    if dataset_type == 'synthetic':
        return
    if dataset_type != 'empirical':
        raise ValueError('Unknown dataset type')
    raise PermissionError('Empirical access disabled: provider approval and documented faculty review/authorization required')

"""Add matched-direct BF16 error ratios to per-group replay results."""


def with_bf16_mae_ratios(row, direct):
    result = {}
    for field, value in row.items():
        result[field] = value
        if field in ("decode_bf16_mae", "full_bf16_mae"):
            baseline = float(direct[field])
            result[f"{field}_ratio_to_direct"] = float(value) / baseline if baseline else ""
    return result

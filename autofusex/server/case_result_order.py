"""Display ordering for case lists, applied before pagination."""


def case_result_rank(result: str, *, execution: str | None = None, status: str | None = None) -> str:
    """Problems, skipped, unfinished/unknown, then passed. Inputs are SQL aliases."""
    if execution:
        problem = f"{execution}.accuracy_status='fail' OR {execution}.function_status<>'pass'"
        passed = f"{execution}.function_status='pass'"
    else:
        problem = f"{result} IN ('fail','invalid')"
        if status:
            problem += f" OR {status}='invalid'"
        passed = f"{result}='pass'"
    return (f"CASE WHEN {result}='skip' THEN 1 WHEN {problem} THEN 0 "
            f"WHEN {passed} THEN 3 ELSE 2 END")

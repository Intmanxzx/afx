"""Wire models shared by FastAPI validation and its generated OpenAPI schema."""
from typing import Any, Optional, Literal
from pydantic import BaseModel, ConfigDict, Field
from autofusex.contracts.profile import PROFILE_CODE_PATTERN


class Payload(BaseModel):
    model_config = ConfigDict(extra='allow', strict=True)


class ProfileSelection(Payload):
    profile_code: str = Field(pattern=f'^{PROFILE_CODE_PATTERN}$')


class RequestKey(Payload):
    request_key: str = Field(min_length=1, max_length=128, description='Idempotency key: reuse only with the identical request.')


class Claim(RequestKey):
    agent_id: str = Field(min_length=1, max_length=64)
    repair: bool = False
    issue_id: Optional[str] = None
    dimension: Optional[Literal['function', 'accuracy', 'performance', 'case_issue']] = None
    backend: Optional[str] = None
    primary_category: Optional[str] = Field(default=None, max_length=128)


class IssuePR(RequestKey):
    pr_url: str = Field(min_length=8, max_length=512)
    verification: dict[str, Any]


class IssueOwnerChange(RequestKey):
    issue_ids: list[str] = Field(min_length=1, max_length=200)
    user_id: str = Field(min_length=1, max_length=64)


class IssueClaimMany(RequestKey):
    issue_ids: list[str] = Field(min_length=1, max_length=200)


class Lease(RequestKey):
    lease_id: str


class IssueUnresolvable(Lease):
    reason: str = Field(min_length=1, max_length=2000)


class IssueRepairProgress(Payload):
    lease_id: str
    case_key: Optional[str] = None
    case_id: Optional[int] = None
    status: Literal['pending', 'running', 'passed', 'failed', 'performance_failed', 'unresolvable', 'skipped']
    reason: Optional[str] = Field(default=None, max_length=2000)


class Verify(RequestKey):
    lease_id: Optional[str] = None
    fix_version: str = Field(min_length=1, max_length=64)
    fix_sha256: str = Field(pattern='^[0-9a-f]{64}$')
    fix_ref: Optional[str] = Field(default=None, max_length=512)
    round_no: None = None
    task_ids: None = None


class VerifyRetry(RequestKey):
    user_ids: Optional[list[str]] = Field(default=None, min_length=1, max_length=100)
    lease_id: Optional[str] = None
    round_no: int = Field(ge=1)
    task_ids: list[int] = Field(min_length=1, max_length=1000)
    fix_version: Optional[str] = Field(default=None, min_length=1, max_length=64)
    fix_sha256: Optional[str] = Field(default=None, pattern='^[0-9a-f]{64}$')


class IssuePins(RequestKey):
    case_keys: list[str] = Field(min_length=1, max_length=200)
    lease_id: Optional[str] = None
    reason: Optional[str] = Field(default=None, max_length=500)


class Knowledge(Payload):
    kind: Literal['bugfix_function', 'bugfix_accuracy', 'perf_tuning', 'fusion_pattern', 'capability', 'best_practice', 'pitfall']
    title: str = Field(min_length=1, max_length=200)
    symptom: str = Field(min_length=1, max_length=8000)
    root_cause: str = Field(min_length=1, max_length=8000)
    solution: str = Field(min_length=1, max_length=8000)
    graph_pattern: Optional[str] = Field(default=None, max_length=1000)
    applicability: Optional[str] = Field(default=None, max_length=4000)
    version_range: Optional[str] = Field(default=None, max_length=128)
    fix_ref: Optional[str] = Field(default=None, max_length=512)
    keywords: Optional[list[str]] = None
    ops: Optional[list[str]] = None
    dtypes: Optional[list[str]] = None
    backends: Optional[list[str]] = None
    body_md: Optional[str] = None


class SubmitKnowledge(Lease):
    knowledge: Knowledge


class ProposeKnowledge(RequestKey):
    knowledge: Knowledge
    measured: bool = False
    agent_id: Optional[str] = None


class KnowledgeStatus(RequestKey):
    status: Literal['draft', 'published', 'deprecated']


class CloseIssue(RequestKey):
    reason: str


class MergeIssue(RequestKey):
    into: str


class Installed(Payload):
    version: str
    sha256: str = Field(pattern='^[0-9a-f]{64}$')


class ClaimRetests(RequestKey):
    case_sources: list[Literal['nnsmith', 'baize_torch']] = Field(default_factory=lambda: ['nnsmith'], min_length=1, max_length=2)
    machine_id: str = Field(min_length=1, max_length=128)
    npu_arch: str = Field(min_length=1, max_length=32)
    installed: dict[str, Installed]
    limit: int = Field(default=5, ge=1, le=20)
    coverage_environment: Optional[dict[str, Any]] = None
    seed_capabilities: Optional[dict[str, Any]] = None


class CompleteRetest(Lease):
    installed: dict[str, Installed]
    exec_uuids: list[str]
    terminal_reason: Optional[str] = Field(default=None, max_length=500)
    coverage_environment: Optional[dict[str, Any]] = None
    coverage_evidence: Optional[list[dict[str, Any]]] = None
    seed_capabilities: Optional[dict[str, Any]] = None


class DiscoveryFilters(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    q: Optional[str] = Field(default=None, max_length=256)
    results: Optional[str] = Field(default=None, max_length=4096)
    selected_backends: Optional[str] = Field(default=None, max_length=4096)
    chips: Optional[str] = Field(default=None, max_length=4096)


class SelectedCases(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    cases: list[str] = Field(min_length=1, max_length=200000, description='Individually selected cases or Baize references.')


class FilteredCases(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    filters: DiscoveryFilters


class PreviousBatch(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    previous_batch: str = Field(min_length=1, max_length=128)


class ManualRetest(RequestKey):
    model_config = ConfigDict(extra="forbid", strict=True)
    force: bool = False
    update_latest_result: bool = False
    exclude: list[str] = Field(default_factory=list, max_length=200000)
    plan_id: str = Field(pattern="^[a-f0-9]{32}$", description="Frozen case set returned by POST /api/retest-plans.")
    backends: list[str] = Field(min_length=1, max_length=4)
    npu_arch: Optional[str] = None
    user_ids: Optional[list[str]] = None
    client_ids: Optional[list[int]] = Field(default=None, max_length=200)
    repetitions: int = Field(default=1, ge=1, le=5)


class RetestParticipants(RequestKey):
    user_ids: list[str] = Field(min_length=1)


class Pins(RequestKey):
    scope: Literal['global', 'feature']
    scope_value: str = ''
    case_keys: Optional[list[str]] = Field(default=None,min_length=1,max_length=200000)
    plan_id: Optional[str] = None
    exclude: list[str] = Field(default_factory=list,max_length=200000)
    reason: Optional[str] = None


class ClientUpdate(RequestKey):
    client_ids: list[int]
    version: Optional[str] = None


class FullRegression(RequestKey):
    client_ids: list[int] = Field(min_length=1, max_length=200)
    update_packages: bool = False
    issue_ids: Optional[list[str]] = Field(default=None, max_length=10000)


class TestdevRunRetest(RequestKey):
    run_ids: list[int] = Field(min_length=1, max_length=200)
    case_ids: Optional[list[int]] = Field(default=None, min_length=1, max_length=500)
    environments: list[str] = Field(min_length=1, max_length=50)
    label: Optional[str] = Field(default=None, max_length=80)
    q: Optional[str] = Field(default=None, max_length=256)
    outcome: Optional[str] = Field(default=None, max_length=256)
    failure_type: Optional[str] = Field(default=None, max_length=256)
    analysis_status: Optional[str] = Field(default=None, max_length=256)
    reason: Optional[str] = Field(default=None, max_length=256)
    issue: Optional[str] = Field(default=None, max_length=256)


class ClientControl(RequestKey):
    client_id: int
    state: Literal['running', 'stopped', 'restart']
    workload: Optional[Literal['fuzz', 'execution', 'retest']] = None


class ComponentUpdate(RequestKey):
    component: Literal['af', 'torch_npu', 'triton', 'cann_toolkit', 'cann_ops']
    mode: Literal['latest', 'date', 'pr'] = 'date'
    date: Optional[str] = Field(default=None, pattern=r'^[0-9]{8}$')
    pr: Optional[str] = Field(default=None, min_length=1, max_length=128)


class ComponentUpdateStatus(Payload):
    machine_id: str = Field(min_length=1, max_length=128)
    status: Literal['claimed', 'running', 'verifying', 'success', 'failed', 'cancelled']
    phase: Optional[str] = Field(default=None, max_length=64)
    message: Optional[str] = Field(default=None, max_length=2000)
    log_tail: Optional[str] = Field(default=None, max_length=4000)
    progress: Optional[int] = Field(default=None, ge=0, le=100)


class Drafts(RequestKey):
    x: str
    y: str
    npu_arch: Optional[str] = None


class Heartbeat(Payload):
    machine_id: str = Field(min_length=1, max_length=128)
    hostname: Optional[str] = None
    client_home: Optional[str] = None
    npu_arch: Optional[str] = None
    afx_version: Optional[str] = None
    devices: Optional[list[str]] = None
    backend_versions: Optional[dict[str, Optional[str]]] = None
    counters: Optional[dict[str, int]] = None
    runtime: Optional[list[dict[str, Any]]] = None
    windows: Optional[list[dict[str, Any]]] = None
    pending_uploads: Optional[int] = Field(default=None, ge=0)
    busy: bool = False
    daemon_state: Optional[Literal['running', 'stopped']] = None
    agent_capability: Optional[dict[str, Any]] = None
    gitcode_configured: Optional[bool] = None


class Client(Payload):
    machine_id: str
    hostname: Optional[str] = None
    npu_arch: Optional[str] = None
    afx_version: Optional[str] = None


class Run(Payload):
    run_uuid: str
    kind: Literal['fuzz', 'retest', 'verify', 'regress', 'import']


class Case(Payload):
    case_key: str
    case_source: Literal['nnsmith', 'baize_tf', 'baize_torch', 'model']
    shape_count: int = Field(ge=1, le=8)
    graph_fingerprint: Optional[str] = None
    is_dynamic: bool = False
    node_count: Optional[int] = None
    op_types: Optional[list[str]] = None
    dtypes: Optional[list[str]] = None
    max_dim: Optional[int] = None
    max_numel: Optional[int] = None
    external_ref: Optional[str] = None
    features: Optional[dict[str, Any]] = None
    metrics: Optional[dict[str, Any]] = None
    spec: Any = None


class Execution(Payload):
    capture_version: int = Field(default=1, ge=1)
    exec_uuid: str
    case: Case
    backend: str
    env: dict[str, Optional[str]]
    e2e_ns: int = Field(ge=0)
    created_at: int = Field(ge=1)
    npu_arch: Optional[str] = None
    function_status: Optional[str] = None
    accuracy_status: Optional[str] = None
    accuracy_ref: Optional[str] = None
    fail_stage: Optional[str] = None
    max_abs_err: Optional[float] = None
    max_rel_err: Optional[float] = None
    compile_ns: Optional[int] = None
    kernel_ns: Optional[int] = None
    log_summary: Optional[str] = None
    log: Optional[str] = None
    detail: Optional[dict[str, Any]] = None
    shapes: Optional[list[dict[str, Any]]] = None


class ClientBatch(Payload):
    operations: list[dict[str, Any]] = Field(min_length=1, max_length=16)


class Upload(RequestKey):
    protocol_version: int = Field(default=1, ge=1)
    client: Client
    run: Run
    items: list[Execution] = Field(min_length=1, max_length=500)


class Configuration(Payload):
    config: Optional[dict[str, Any]] = Field(default=None, description='Full configuration snapshot; null restores inheritance. Validated by the shared client configuration validator.')


class Settings(Payload):
    changes: dict[str, Any]
    base_revisions: dict[str, int]

class ClassificationRules(Payload):
    rules: list[dict[str, Any]]
    base_revision: Optional[int] = None

class ClassificationRefresh(Payload):
    rules: Optional[list[dict[str, Any]]] = None
    apply: bool = False
    batch_id: Optional[str] = None

class ClassificationJob(RequestKey):
    rules: Optional[list[dict[str, Any]]] = None
    preview_id: Optional[str] = None


class Application(Payload):
    user_id: str


class Receipt(Payload):
    receipt: str


class Review(Payload):
    id: int
    action: Literal['approve', 'reject']
    role: Literal['developer', 'admin'] = 'developer'


class Manage(Payload):
    user_id: str
    action: Literal['enable', 'disable', 'role', 'reset-token', 'set-password']
    role: Optional[Literal['developer', 'admin']] = None
    password: Optional[str] = Field(default=None, max_length=128)


class Login(Payload):
    user_id: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=128)
    remember: bool = True


class PasswordChange(Payload):
    old_password: Optional[str] = Field(default=None, max_length=128)
    new_password: str = Field(min_length=8, max_length=128)


class PasswordChangePublic(Payload):
    user_id: str = Field(min_length=1, max_length=64)
    old_password: str = Field(min_length=1, max_length=128)
    new_password: str = Field(min_length=8, max_length=128)


class FeedbackSubmit(Payload):
    kind: Literal['suggestion', 'issue'] = 'suggestion'
    content: str = Field(min_length=1, max_length=4000)


class FeedbackStatus(Payload):
    status: Literal['open', 'resolved']
    note: Optional[str] = Field(default=None, max_length=2000)


class AgentAnalysisClaim(Payload):
    machine_id: str = Field(min_length=1, max_length=128)
    capability: dict[str, Any]
    limit: int = Field(default=1, ge=1, le=16)


class AgentAnalysisProgress(Payload):
    machine_id: str = Field(min_length=1, max_length=128)
    lease_id: str = Field(min_length=1, max_length=64)
    phase: str = Field(default="running", min_length=1, max_length=64)
    message: Optional[str] = Field(default=None, max_length=2000)


class AgentAnalysisComplete(RequestKey):
    machine_id: str = Field(min_length=1, max_length=128)
    lease_id: str = Field(min_length=1, max_length=64)
    attempt: int = Field(ge=1, le=3)
    status: Literal["success", "insufficient_evidence", "failed", "timeout"]
    finding: Optional[dict[str, Any]] = None
    agent: Optional[dict[str, Any]] = None
    retryable: bool = False
    error: Optional[str] = Field(default=None, max_length=2000)


class AgentClusterClaim(Payload):
    machine_id: str = Field(min_length=1, max_length=128)
    capability: dict[str, Any]


class AgentClusterComplete(RequestKey):
    machine_id: str = Field(min_length=1, max_length=128)
    lease_id: str = Field(min_length=1, max_length=64)
    attempt: int = Field(ge=1, le=3)
    status: Literal["success", "failed", "timeout"]
    base_cluster_revision: Optional[int] = Field(default=None, ge=0)
    operations: Optional[list[dict[str, Any]]] = Field(default=None, max_length=1000)
    retryable: bool = False
    error: Optional[str] = Field(default=None, max_length=2000)


class Success(BaseModel):
    schema_version: Literal[1] = 1
    ok: Literal[True] = True
    data: Any = Field(description='Operation-specific business result, including extensible database projections.')


class RetestPlanResult(BaseModel):
    plan_id: str
    count: int


class RetestPlanResponse(Success):
    data: RetestPlanResult


class RetestBatchResult(BaseModel):
    batch: str
    cases: int
    tasks: int = Field(description='Tasks generated by the first cursor page.')
    skipped_without_arch: int
    skipped_no_coverage: int


class RetestBatchResponse(Success):
    data: RetestBatchResult


class ErrorDetail(BaseModel):
    code: str
    message: str


class Error(BaseModel):
    schema_version: Literal[1] = 1
    ok: Literal[False] = False
    error: ErrorDetail


class SourceBundle(Payload):
    case: dict[str, Any]
    files: dict[str, str]


class BaizeSource(Payload):
    path: str = Field(min_length=1, max_length=1024)
    data: str = Field(max_length=700000)


class TestdevSync(Payload):
    repo: Optional[str] = Field(default=None, max_length=1024)
    ref: str = Field(default='master', min_length=1, max_length=128)
    suite: str = Field(default='AutoFuse', max_length=128)
    limit: int = Field(default=500, ge=0, le=100000)


class TestdevFramework(Payload):
    framework: str = Field(min_length=1, max_length=32)


class TestdevRun(Payload):
    case_ids: Optional[list[int]] = Field(default=None, max_length=500)
    case_names: Optional[list[str]] = Field(default=None, max_length=500)
    frameworks: Optional[dict[str, str]] = None
    label: Optional[str] = Field(default=None, max_length=80)
    all_cases: bool = False
    framework: Optional[str] = Field(default=None, max_length=32)
    q: Optional[str] = Field(default=None, max_length=256)
    directory: Optional[str] = Field(default=None, max_length=256)
    repo_consistent: Optional[str] = Field(default=None, max_length=32)
    environments: Optional[list[str]] = None
    run_kind: Literal["batch", "retest"] = "batch"


class TestdevEdit(Payload):
    source: str = Field(min_length=1, max_length=600000)


class TestdevReset(Payload):
    case_ids: Optional[list[int]] = None
    all: bool = False


class TestdevImport(Payload):
    name: str = Field(min_length=1, max_length=200)
    source: str = Field(min_length=1, max_length=600000)


class TestdevResume(RequestKey):
    environments: Optional[list[str]] = Field(default=None, max_length=50)


class PlogClaim(Payload):
    machine_id: str = Field(min_length=1, max_length=128)


class TestdevRetryTasks(RequestKey):
    task_ids: Optional[list[int]] = Field(default=None, min_length=1, max_length=5000)
    q: Optional[str] = Field(default=None, max_length=256)
    outcome: Optional[str] = Field(default=None, max_length=256)
    failure_type: Optional[str] = Field(default=None, max_length=256)
    analysis_status: Optional[str] = Field(default=None, max_length=256)
    reason: Optional[str] = Field(default=None, max_length=256)
    issue: Optional[str] = Field(default=None, max_length=256)


class TestdevClaim(Payload):
    machine_id: str = Field(min_length=1, max_length=128)
    limit: int = Field(default=10, ge=1, le=50)
    versions: Optional[dict[str, Optional[str]]] = None
    run_kinds: Optional[list[Literal['batch', 'retest', 'mainline']]] = None


class MainlineCreate(Payload):
    machine_id: str = Field(min_length=1, max_length=128)
    label: Optional[str] = Field(default=None, max_length=80)
    update_packages: bool = True
    issue_ids: Optional[list[str]] = Field(default=None, max_length=10000)


class MainlineMachine(Payload):
    machine_id: str = Field(min_length=1, max_length=128)


class MainlineProgress(MainlineMachine):
    phase: Optional[str] = Field(default=None, max_length=64)
    message: Optional[str] = Field(default=None, max_length=2000)
    log_tail: Optional[str] = Field(default=None, max_length=4000)


class MainlineFail(MainlineMachine):
    error: str = Field(min_length=1, max_length=2000)



class TestdevComplete(Payload):
    result: str = Field(default='pass', max_length=200)
    log: str = Field(default='', max_length=100000)


class SourceJob(RequestKey):
    spec: dict[str, Any]


class SourceClaim(Payload):
    machine_id: str = Field(min_length=1, max_length=128)


class IssueTreatment(RequestKey):
    treatment: Literal['ignore', 'low', 'normal', 'high']
    reason: str = Field(default='', max_length=500)


class IssueStatus(RequestKey):
    status: Literal['open', 'claimed', 'verifying', 'regressing', 'summarizing', 'closed']
    expected_status: Literal['open', 'claimed', 'verifying', 'regressing', 'summarizing', 'resolved', 'closed']
    reason: str = Field(min_length=1, max_length=500)


class IssueReport(RequestKey):
    content: str = Field(min_length=1, max_length=1000000)
    expected_report_id: int | None = None


class RoundCancel(RequestKey):
    round_no: int = Field(ge=1)
    task_ids: list[int] = Field(min_length=1, max_length=1000)


class IssueAssignment(RequestKey):
    task_id: int | None = Field(default=None, ge=1)
    skip_existing: bool = False
    npu_arch: str | None = Field(default=None, max_length=32)
    target_issue_id: str | None = None
    issue_type: Literal['F', 'A', 'P', 'C', 'MF', 'MA', 'MP', 'HF', 'HA', 'HP'] | None = None
    title: str | None = Field(default=None, max_length=300)
    report: str | None = Field(default=None, max_length=1000000)
    expected_issue_ids: list[str] | None = None
    reason: str = Field(default='', max_length=500)

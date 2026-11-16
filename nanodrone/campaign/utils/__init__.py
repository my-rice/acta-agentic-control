from __future__ import annotations

from campaign.utils.artifacts import (
    append_log_line,
    atomic_write_json,
    atomic_write_text,
    local_timestamp,
    read_json,
    read_json_object,
    write_json_guarded,
)

from campaign.utils.commands import (
    run_evaluate_command,
    run_timing_command,
)

from campaign.utils.config import (
    current_goal_version,
    load_campaign_context,
    load_goals,
    load_qualitative_config,
    require_list,
    require_explicit_config_path,
    resolve_cli_config_path,
    validate_goal_document,
    validate_protocol_against_prepare,
)

from campaign.utils.guardrails import (
    assert_configured_paths_are_not_test_outputs,
    evaluate_guardrails,
    write_guardrails_result,
)

from campaign.utils.metrics import (
    evidence_id,
    metric_value,
)

from campaign.utils.paths import (
    TASK_ROOT,
    REPO_ROOT,
    campaign_path,
    archive_fold_name,
    build_incumbent_pointer,
    configured_archive_folds,
    incumbent_path,
    read_current_incumbent_pointer,
    validate_incumbent_pointer,
    write_incumbent_pointer,
)

from campaign.utils.results import (
    append_journal_entry,
    append_preference_extension_event,
    append_results_row,
    journal_path,
)

from campaign.utils.run_state import (
    append_run_status,
    iter_run_dirs,
    next_run_id,
    parse_run_id,
    read_run_state,
    write_run_state,
)

from campaign.utils.yaml import (
    dump_minimal_yaml,
    load_minimal_yaml,
)

__all__ = [
    "TASK_ROOT",
    "REPO_ROOT",
    "append_journal_entry",
    "append_log_line",
    "append_preference_extension_event",
    "append_results_row",
    "append_run_status",
    "archive_fold_name",
    "assert_configured_paths_are_not_test_outputs",
    "atomic_write_json",
    "atomic_write_text",
    "build_incumbent_pointer",
    "campaign_path",
    "configured_archive_folds",
    "current_goal_version",
    "dump_minimal_yaml",
    "evaluate_guardrails",
    "evidence_id",
    "incumbent_path",
    "iter_run_dirs",
    "journal_path",
    "load_campaign_context",
    "load_goals",
    "load_minimal_yaml",
    "load_qualitative_config",
    "local_timestamp",
    "metric_value",
    "next_feedback_id",
    "next_run_id",
    "parse_run_id",
    "read_json",
    "read_json_object",
    "read_current_incumbent_pointer",
    "read_run_state",
    "require_explicit_config_path",
    "require_list",
    "resolve_cli_config_path",
    "run_evaluate_command",
    "run_timing_command",
    "validate_goal_document",
    "validate_incumbent_pointer",
    "validate_protocol_against_prepare",
    "write_guardrails_result",
    "write_incumbent_pointer",
    "write_json_guarded",
    "write_run_state",
]

from campaign.utils.records import next_feedback_id

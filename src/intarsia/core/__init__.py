"""The foundation of intarsia: event logs, result tables, pieces, errors and small utilities.

Everything here depends on NumPy and the standard library only.
"""

from intarsia.core._arrays import nested_lists, object_array, plain_scalars, read_only, unmasked
from intarsia.core._factorize import factorize, is_missing, normalize_activities, normalize_case_ids
from intarsia.core._factorize import integer_ids as integer_ids
from intarsia.core._lazy import resolve_feature
from intarsia.core._optional import import_optional
from intarsia.core._pipe import Pipeable
from intarsia.core._text import (
    count_noun,
    display_width,
    format_cell,
    format_grid,
    format_timestamps,
    pad,
    pluralize,
    truncate,
)
from intarsia.core.checks import (
    MissingActivityWarning,
    ignore_missing_activities,
    warn_missing_activities,
)
from intarsia.core.errors import (
    ColumnNotFoundError,
    EmptyLogError,
    FeatureNotAvailableError,
    IntarsiaError,
    MissingRoleError,
    MissingValueError,
    ModelError,
    OptionalDependencyError,
    OptionError,
    ParseError,
    PieceError,
    SchemaError,
    SearchBudgetError,
)
from intarsia.core.log import EventLog, Trace, concat
from intarsia.core.options import check_choice, check_range, option_error
from intarsia.core.piece import (
    REDACTED,
    FunctionPiece,
    Piece,
    PieceFactory,
    Pipeline,
    as_piece,
    piece,
    pipeline,
)
from intarsia.core.result import Result, result_html, result_text
from intarsia.core.rng import Seed, as_rng
from intarsia.core.roles import AUTO, ROLE_NAMES, Auto, Roles, infer_roles
from intarsia.core.table import (
    COUNT,
    PVALUE,
    SECONDS,
    SHARE,
    SHARE_POINTS,
    Table,
    UnitFrom,
    as_column,
    format_difference,
    format_unit,
    unit_from,
)
from intarsia.core.time import (
    DurationLike,
    TimestampLike,
    humanize_duration,
    parse_duration,
    parse_timestamp,
    to_datetime64,
    to_seconds,
)

__all__ = [
    "AUTO",
    "COUNT",
    "PVALUE",
    "REDACTED",
    "ROLE_NAMES",
    "SECONDS",
    "SHARE",
    "SHARE_POINTS",
    "Auto",
    "ColumnNotFoundError",
    "DurationLike",
    "EmptyLogError",
    "EventLog",
    "FeatureNotAvailableError",
    "FunctionPiece",
    "IntarsiaError",
    "MissingActivityWarning",
    "MissingRoleError",
    "MissingValueError",
    "ModelError",
    "OptionError",
    "OptionalDependencyError",
    "ParseError",
    "Piece",
    "PieceError",
    "PieceFactory",
    "Pipeable",
    "Pipeline",
    "Result",
    "Roles",
    "SchemaError",
    "SearchBudgetError",
    "Seed",
    "Table",
    "TimestampLike",
    "Trace",
    "UnitFrom",
    "as_column",
    "as_piece",
    "as_rng",
    "check_choice",
    "check_range",
    "concat",
    "count_noun",
    "display_width",
    "factorize",
    "format_cell",
    "format_difference",
    "format_grid",
    "format_timestamps",
    "format_unit",
    "humanize_duration",
    "ignore_missing_activities",
    "import_optional",
    "infer_roles",
    "integer_ids",
    "is_missing",
    "nested_lists",
    "normalize_activities",
    "normalize_case_ids",
    "object_array",
    "option_error",
    "pad",
    "parse_duration",
    "parse_timestamp",
    "piece",
    "pipeline",
    "plain_scalars",
    "pluralize",
    "read_only",
    "resolve_feature",
    "result_html",
    "result_text",
    "to_datetime64",
    "to_seconds",
    "truncate",
    "unit_from",
    "unmasked",
    "warn_missing_activities",
]


def __dir__() -> list[str]:
    return list(__all__)

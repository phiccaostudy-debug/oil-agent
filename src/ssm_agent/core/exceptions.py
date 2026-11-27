"""Domain-specific exceptions for SSM-Mediated Cognitive Agent."""


class SSMAgentError(Exception):
    """Base exception for all SMCA errors."""


class PointerIntegrityError(SSMAgentError):
    """Raised when a ByteSpanPointer fails byte-length, UTF-8, or SHA-256 verification."""


class PointerNotFoundError(SSMAgentError):
    """Raised when a requested chunk_id or pointer does not exist in RawMemoryStore."""


class SkillNotUnlockedError(SSMAgentError):
    """Raised when the Executor attempts to invoke a skill not unlocked by SkillRouter."""


class SkillRegistrationError(SSMAgentError):
    """Raised when skill registration fails due to invalid or duplicate descriptors."""


class CheckpointCompatibilityError(SSMAgentError):
    """Raised when loading an incompatible SSM checkpoint."""


class LLMProtocolError(SSMAgentError):
    """Raised when an LLM client returns malformed or invalid structured output."""


class WorkspacePathError(SSMAgentError, PermissionError):
    """Raised when a tool path escapes the sandboxed workspace_root."""

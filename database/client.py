import logging

from supabase import Client, create_client

from config import settings

logger = logging.getLogger(__name__)

_client: Client | None = None


def get_supabase() -> Client | None:
    """Return a shared Supabase client, or None when credentials are not configured."""
    global _client
    if _client is not None:
        return _client
    if not settings.supabase_url or not settings.supabase_key:
        logger.warning("Supabase credentials not configured – persistence disabled")
        return None
    _client = create_client(settings.supabase_url, settings.supabase_key)
    return _client

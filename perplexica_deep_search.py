"""
title: Vane Deep Search
description: Deep web research using Vane (Perplexica 2.x) - AI-powered answering engine
author: Ankur & Sumati (Updated for Vane API)
version: 19.0
"""

import requests
import uuid
import json
import asyncio
from typing import Optional, List, Dict, Any, Callable, Awaitable
from pydantic import BaseModel, Field


class Tools:
    class Valves(BaseModel):
        """Admin-only settings (connection/auth)"""

        VANE_URL: str = Field(
            default="http://host.docker.internal:8090",
            description="Vane API endpoint (backend URL on port 8090)",
        )
        CHAT_MODEL_PROVIDER_ID: str = Field(
            default="",
            description="Chat model provider UUID (get from /api/providers). Leave empty to auto-fetch.",
        )
        CHAT_MODEL_KEY: str = Field(
            default="moonshotai/kimi-k2.5",
            description="Chat model key from /api/providers (e.g., 'moonshotai/kimi-k2.5')",
        )
        EMBEDDING_MODEL_PROVIDER_ID: str = Field(
            default="",
            description="Embedding model provider UUID (get from /api/providers). Leave empty to auto-fetch.",
        )
        EMBEDDING_MODEL_KEY: str = Field(
            default="Xenova/nomic-embed-text-v1",
            description="Embedding model key from /api/providers (e.g., 'Xenova/nomic-embed-text-v1')",
        )

    class UserValves(BaseModel):
        """User-configurable settings"""

        # === SEARCH SETTINGS ===
        FOCUS_MODE: str = Field(
            default="webSearch",
            description="🔍 Focus mode: webSearch/academicSearch/discussionsSearch/youtubeSearch/paperSearch",
        )
        OPTIMIZATION_MODE: str = Field(
            default="balanced", description="⚡ speed/balanced/quality"
        )
        TIMEOUT_SEARCH: int = Field(
            default=900,
            description="⏱️ Main search timeout in seconds (900=15min for quality mode). Speed mode: ~120s, Balanced: ~300s, Quality: 600-900s+",
        )
        # === MODEL OVERRIDE ===
        OVERRIDE_CHAT_MODEL_KEY: Optional[str] = Field(
            default=None,
            description="Override admin chat model key (e.g., 'moonshotai/kimi-k2.5')",
        )

        # === PARALLEL FETCH ===
        FETCH_IMAGES: bool = Field(
            default=False, description="🖼️ Fetch images (adds time)"
        )
        FETCH_VIDEOS: bool = Field(
            default=False, description="🎬 Fetch videos (adds time)"
        )
        FETCH_SUGGESTIONS: bool = Field(
            default=False, description="💡 Fetch suggestions"
        )
        TIMEOUT_SECONDARY: int = Field(
            default=60, description="⏱️ Secondary endpoints timeout (seconds)"
        )

        # === OUTPUT LIMITS ===
        MAX_SOURCES: int = Field(default=10, description="📄 Max sources to display")
        MAX_IMAGES: int = Field(default=4, description="🖼️ Max images to display")
        MAX_VIDEOS: int = Field(default=3, description="🎬 Max videos to display")

        # === DISPLAY OPTIONS ===
        SHOW_SOURCES: bool = Field(default=True, description="📚 Show sources section")
        DEBUG_MODE: bool = Field(default=False, description="🐛 Show debug info")

    def __init__(self):
        self.valves = self.Valves()
        self.user_valves = self.UserValves()
        self._providers_cache: Optional[List[Dict]] = None

    def _get_providers(self) -> List[Dict]:
        """Fetch available providers from Vane API."""
        if self._providers_cache is not None:
            return self._providers_cache
        try:
            response = requests.get(
                f"{self.valves.VANE_URL}/api/providers",
                timeout=10,
            )
            if response.ok:
                data = response.json()
                self._providers_cache = data.get("providers", [])
                return self._providers_cache
        except Exception:
            pass
        return []

    def _find_provider_id(
        self, model_key: str, model_type: str = "chat"
    ) -> Optional[str]:
        """Find provider UUID for a given model key."""
        providers = self._get_providers()
        for provider in providers:
            provider_id = provider.get("id", "")
            if model_type == "chat":
                models = provider.get("chatModels", [])
            else:
                models = provider.get("embeddingModels", [])
            for model in models:
                if model.get("key") == model_key:
                    return provider_id
        return None

    def _get_available_models(self) -> Dict[str, List[str]]:
        """Get lists of available chat and embedding model keys."""
        providers = self._get_providers()
        chat_models = []
        embedding_models = []
        for provider in providers:
            for model in provider.get("chatModels", []):
                chat_models.append(model.get("key"))
            for model in provider.get("embeddingModels", []):
                embedding_models.append(model.get("key"))
        return {"chat": chat_models, "embedding": embedding_models}

    def _get_model_config(self) -> Dict[str, Any]:
        """Get the model configuration for Vane API with proper provider IDs."""
        chat_key = (
            self.user_valves.OVERRIDE_CHAT_MODEL_KEY or self.valves.CHAT_MODEL_KEY
        )
        embedding_key = self.valves.EMBEDDING_MODEL_KEY

        # Use configured provider IDs or auto-detect
        chat_provider_id = self.valves.CHAT_MODEL_PROVIDER_ID
        embedding_provider_id = self.valves.EMBEDDING_MODEL_PROVIDER_ID

        if not chat_provider_id:
            chat_provider_id = self._find_provider_id(chat_key, "chat")
        if not embedding_provider_id:
            embedding_provider_id = self._find_provider_id(embedding_key, "embedding")

        return {
            "chatModel": {
                "providerId": chat_provider_id or "",
                "key": chat_key,
            },
            "embeddingModel": {
                "providerId": embedding_provider_id or "",
                "key": embedding_key,
            },
        }

    def _focus_mode_to_sources(self, focus_mode: str) -> List[str]:
        """Convert focus mode to sources array for Vane API."""
        mode_map = {
            "webSearch": ["web"],
            "academicSearch": ["academic"],
            "discussionsSearch": ["discussions"],
            "youtubeSearch": ["web"],  # YouTube is handled via web search
            "paperSearch": ["academic"],
        }
        return mode_map.get(focus_mode, ["web"])

    def _fetch_secondary_sync(self, endpoint: str, query: str) -> Any:
        """Fetch from secondary endpoints with short timeout."""
        try:
            payload = {"query": query, "history": []}
            response = requests.post(
                f"{self.valves.VANE_URL}/api/{endpoint}",
                json=payload,
                headers={"Content-Type": "application/json"},
                timeout=self.user_valves.TIMEOUT_SECONDARY,
            )
            if response.ok:
                data = response.json()
                if isinstance(data, list):
                    return data
                return data.get(endpoint, data.get("data", []))
            return []
        except Exception as e:
            return [{"_error": str(e)}]

    async def deep_search(
        self,
        query: str,
        optimization: Optional[str] = None,
        __event_emitter__: Callable[[dict], Awaitable[None]] = None,
    ) -> str:
        """Perform deep web research using Vane (Perplexica 2.x)."""

        async def emit(event_type: str, data: dict):
            if __event_emitter__:
                await __event_emitter__({"type": event_type, "data": data})

        try:
            await emit("status", {"description": "🔍 Searching Vane...", "done": False})

            opt_mode = optimization or self.user_valves.OPTIMIZATION_MODE
            focus_mode = self.user_valves.FOCUS_MODE
            sources = self._focus_mode_to_sources(focus_mode)

            # Adjust timeout based on optimization mode
            timeout = self.user_valves.TIMEOUT_SEARCH
            if opt_mode == "speed":
                timeout = min(timeout, 120)
            elif opt_mode == "quality":
                timeout = max(timeout, 900)  # At least 15 min for quality mode

            # === MAIN SEARCH PAYLOAD (Vane 2.x format) ===
            model_config = self._get_model_config()

            # Validate models are configured correctly
            if not model_config["chatModel"]["providerId"]:
                available = self._get_available_models()
                error_msg = (
                    f"❌ Model Configuration Error\n\nChat model '{model_config['chatModel']['key']}' not found.\n\n**Available chat models:**\n"
                    + "\n".join([f"- {m}" for m in available["chat"]])
                    + "\n\n**Available embedding models:**\n"
                    + "\n".join([f"- {m}" for m in available["embedding"]])
                )
                await emit(
                    "status", {"description": "❌ Model not found", "done": True}
                )
                return error_msg

            if not model_config["embeddingModel"]["providerId"]:
                available = self._get_available_models()
                error_msg = (
                    f"❌ Model Configuration Error\n\nEmbedding model '{model_config['embeddingModel']['key']}' not found.\n\n**Available chat models:**\n"
                    + "\n".join([f"- {m}" for m in available["chat"]])
                    + "\n\n**Available embedding models:**\n"
                    + "\n".join([f"- {m}" for m in available["embedding"]])
                )
                await emit(
                    "status", {"description": "❌ Model not found", "done": True}
                )
                return error_msg

            search_payload = {
                "query": query,
                "history": [],
                "sources": sources,
                "optimizationMode": opt_mode,
                "stream": False,
                **model_config,
            }

            if self.user_valves.DEBUG_MODE:
                debug_payload = {
                    k: v for k, v in search_payload.items() if k != "history"
                }
                await emit(
                    "status",
                    {
                        "description": f"📤 Payload: {json.dumps(debug_payload, indent=2)[:300]}...",
                        "done": False,
                    },
                )

            # === DO MAIN SEARCH FIRST ===
            await emit(
                "status",
                {
                    "description": f"🔍 Querying ({opt_mode} mode, {timeout}s timeout)...",
                    "done": False,
                },
            )

            loop = asyncio.get_event_loop()
            search_response = await loop.run_in_executor(
                None,
                lambda: requests.post(
                    f"{self.valves.VANE_URL}/api/search",
                    json=search_payload,
                    headers={"Content-Type": "application/json"},
                    timeout=timeout,
                ),
            )

            # === PROCESS MAIN RESPONSE ===
            if search_response.status_code != 200:
                error_text = search_response.text[:1500]
                try:
                    error_json = search_response.json()
                    error_text = json.dumps(error_json, indent=2)
                except:
                    pass

                # Get available models for reference
                available = self._get_available_models()
                models_info = (
                    f"\n\n**Available chat models:**\n"
                    + "\n".join([f"- {m}" for m in available["chat"]])
                    + "\n\n**Available embedding models:**\n"
                    + "\n".join([f"- {m}" for m in available["embedding"]])
                )

                error_msg = f"❌ Vane Error: HTTP {search_response.status_code}\n\n**Response:**\n```\n{error_text}\n```\n\n**Your config:**\n- Chat: {model_config['chatModel']['providerId']}/{model_config['chatModel']['key']}\n- Embedding: {model_config['embeddingModel']['providerId']}/{model_config['embeddingModel']['key']}{models_info}"
                await emit("status", {"description": "❌ Failed", "done": True})
                return error_msg

            data = search_response.json()
            message = data.get("message", "")
            sources_list = data.get("sources", [])

            await emit(
                "status", {"description": "📝 Processing results...", "done": False}
            )

            # === FETCH SECONDARY DATA ONLY IF MAIN SUCCEEDED ===
            images, videos = [], []

            if self.user_valves.FETCH_IMAGES:
                await emit(
                    "status", {"description": "🖼️ Fetching images...", "done": False}
                )
                images = await loop.run_in_executor(
                    None, lambda: self._fetch_secondary_sync("images", query)
                )

            if self.user_valves.FETCH_VIDEOS:
                await emit(
                    "status", {"description": "🎬 Fetching videos...", "done": False}
                )
                videos = await loop.run_in_executor(
                    None, lambda: self._fetch_secondary_sync("videos", query)
                )

            # === BUILD OUTPUT ===
            output_parts = [f"## 🔬 Research: {query}\n\n"]

            # Debug info
            if self.user_valves.DEBUG_MODE:
                output_parts.append(
                    f"```\nVane URL: {self.valves.VANE_URL}\nFocus: {focus_mode}\nSources: {sources}\nMode: {opt_mode}\nChat Model: {model_config['chatModel']['key']}\nEmbedding: {model_config['embeddingModel']['key']}\nSources Found: {len(sources_list)}\n```\n\n"
                )

            # Main content
            if message:
                output_parts.append(message)
            else:
                output_parts.append("*No content returned from Vane.*")

            # Images section
            if self.user_valves.FETCH_IMAGES and images:
                valid_images = [
                    img
                    for img in images
                    if isinstance(img, dict) and not img.get("_error")
                ]
                if valid_images:
                    output_parts.append("\n\n---\n### 🖼️ Images\n\n")
                    for img in valid_images[: self.user_valves.MAX_IMAGES]:
                        img_url = (
                            img.get("img_src") or img.get("url") or img.get("src", "")
                        )
                        if img_url:
                            output_parts.append(f"![Image]({img_url})\n\n")

            # Videos section
            if self.user_valves.FETCH_VIDEOS and videos:
                valid_videos = [
                    v for v in videos if isinstance(v, dict) and not v.get("_error")
                ]
                if valid_videos:
                    output_parts.append("\n\n---\n### 🎬 Videos\n\n")
                    for vid in valid_videos[: self.user_valves.MAX_VIDEOS]:
                        vid_url = vid.get("url") or vid.get("link", "")
                        if vid_url:
                            output_parts.append(
                                f"- [{vid.get('title', 'Video')}]({vid_url})\n"
                            )

            # Sources section
            if self.user_valves.SHOW_SOURCES and sources_list:
                output_parts.append("\n\n---\n### 📚 Sources\n\n")
                for i, src in enumerate(
                    sources_list[: self.user_valves.MAX_SOURCES], 1
                ):
                    metadata = src.get("metadata", {}) if isinstance(src, dict) else {}
                    title = (
                        metadata.get("title", "Source")
                        if isinstance(metadata, dict)
                        else "Source"
                    )
                    url = metadata.get("url", "") if isinstance(metadata, dict) else ""
                    output_parts.append(f"{i}. [{title}]({url})\n")

            final_output = "".join(output_parts)
            await emit("message", {"content": final_output})
            await emit("status", {"description": "✅ Complete", "done": True})

            return final_output

        except requests.exceptions.Timeout:
            used_timeout = (
                timeout if "timeout" in locals() else self.user_valves.TIMEOUT_SEARCH
            )
            error_msg = f"⏱️ **Timeout Error**\n\nThe search exceeded the {used_timeout}s timeout. Quality mode searches can take 10+ minutes with slower models.\n\n**Try:**\n- Using `speed` mode (~30-60s) or `balanced` mode (~2-5min)\n- Increasing TIMEOUT_SEARCH in settings (current: {self.user_valves.TIMEOUT_SEARCH}s)\n- Using a faster chat model\n- Checking available providers: `{self.valves.VANE_URL}/api/providers`"
            await emit("status", {"description": "⏱️ Timeout", "done": True})
            return error_msg

        except Exception as e:
            import traceback

            error_msg = (
                f"❌ Error: {str(e)}\n\n```\n{traceback.format_exc()[:1000]}\n```"
            )
            await emit("status", {"description": "❌ Error", "done": True})
            return error_msg

    async def web_search(
        self, query: str, __event_emitter__: Callable[[dict], Awaitable[None]] = None
    ) -> str:
        """Quick web search using Vane with speed mode (fastest)."""
        # Store original values temporarily
        orig_mode = self.user_valves.OPTIMIZATION_MODE
        orig_fetch_images = self.user_valves.FETCH_IMAGES
        orig_fetch_videos = self.user_valves.FETCH_VIDEOS

        try:
            self.user_valves.OPTIMIZATION_MODE = "speed"
            self.user_valves.FETCH_IMAGES = False
            self.user_valves.FETCH_VIDEOS = False
            result = await self.deep_search(
                query, optimization="speed", __event_emitter__=__event_emitter__
            )
        finally:
            # Restore original values
            self.user_valves.OPTIMIZATION_MODE = orig_mode
            self.user_valves.FETCH_IMAGES = orig_fetch_images
            self.user_valves.FETCH_VIDEOS = orig_fetch_videos

        return result

    async def research(
        self, query: str, __event_emitter__: Callable[[dict], Awaitable[None]] = None
    ) -> str:
        """Balanced research using Vane (recommended)."""
        return await self.deep_search(
            query, optimization="balanced", __event_emitter__=__event_emitter__
        )

    async def deep_research(
        self, query: str, __event_emitter__: Callable[[dict], Awaitable[None]] = None
    ) -> str:
        """Deep research using Vane quality mode (slowest but most thorough)."""
        return await self.deep_search(
            query, optimization="quality", __event_emitter__=__event_emitter__
        )
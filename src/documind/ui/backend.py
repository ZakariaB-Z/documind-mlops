"""How the Streamlit front end reaches DocuMind: ApiBackend, which sends everything to the FastAPI server (uvicorn documind.api.main:app).
The pages never touch the models or the database: the API owns both.

Every method that needs a signed-in user takes the session `token` as first argument (None = guest: reading works, nothing is saved).
Failures are always BackendError(status, detail) with a message that can be shown to the person as it is.
"""

from __future__ import annotations


class BackendError(Exception):
    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status, self.detail = status, detail


class ApiBackend:
    """Everything goes through the FastAPI server. `session` is `requests` by default; any object with get/post/patch/delete working like it does is accepted (tests)."""

    kind = "api"

    def __init__(self, base_url: str, session=None, timeout: float = 300.0):
        if session is None:
            import requests

            session = requests
        self.base, self.s = base_url.rstrip("/"), session
        self.kw = (
            {"timeout": timeout}
            if session.__class__.__module__.startswith("requests") or session.__class__.__name__ == "module"
            else {}
        )

    def _req(self, method: str, path: str, token: str | None = None, raw: bool = False, **kw):
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        try:
            r = getattr(self.s, method)(self.base + path, headers=headers, **self.kw, **kw)
        except Exception as exc:  # connection refused, timeout ...
            raise BackendError(0, f"Cannot reach the API at {self.base or 'the server'}: {exc}") from exc
        if r.status_code != 200:
            try:
                detail = r.json().get("detail", r.text)
            except ValueError:
                detail = r.text
            raise BackendError(r.status_code, detail if isinstance(detail, str) else str(detail))
        return r if raw else r.json()

    def available(self) -> dict:
        return self._req("get", "/health").get("models", {})

    def register(self, name: str, email: str, password: str) -> dict:
        return self._req("post", "/auth/register", json={"name": name, "email": email, "password": password})

    def login(self, email: str, password: str) -> dict:
        return self._req("post", "/auth/login", json={"email": email, "password": password})

    def logout(self, token: str) -> None:
        self._req("post", "/auth/logout", token)

    def me(self, token: str) -> dict:
        return self._req("get", "/auth/me", token)

    def rename(self, token: str, name: str) -> dict:
        return self._req("patch", "/auth/me", token, json={"name": name})

    def change_password(self, token: str, current: str, new: str) -> None:
        self._req("post", "/auth/password", token, json={"current": current, "new": new})

    def delete_account(self, token: str, password: str) -> None:
        self._req("post", "/auth/delete", token, json={"password": password})

    def stats(self, token: str) -> dict:
        return self._req("get", "/stats", token)

    def history(self, token: str) -> list[dict]:
        return self._req("get", "/history", token)

    def history_item(self, token: str, hid: int) -> dict:
        return self._req("get", f"/history/{hid}", token)

    def history_image(self, token: str, hid: int) -> bytes | None:
        try:
            return self._req("get", f"/scans/{hid}/image", token, raw=True).content
        except BackendError as exc:
            if exc.status == 404:
                return None
            raise

    def delete_history(self, token: str, hid: int) -> None:
        self._req("delete", f"/history/{hid}", token)

    def review_queue(self, token: str, status: str = "pending") -> dict:
        """{"counts": {pending, validated, rejected, auto}, "items": [...]} for one status ("all" = every document)."""
        return self._req("get", "/review", token, params={"status": status})

    def review_counts(self, token: str) -> dict:
        return self._req("get", "/review/counts", token)

    def set_review(self, token: str, hid: int, status: str, note: str = "") -> dict:
        return self._req("post", f"/history/{hid}/review", token, json={"status": status, "note": note})

    def dataset_zip(self, token: str) -> bytes:
        return self._req("get", "/dataset/export", token, raw=True).content

    def extract(self, token: str | None, data: bytes, filename: str, doc_type: str = "auto") -> dict:
        return self._req("post", "/extract", token, params={"doc_type": doc_type}, files={"file": (filename, data)})

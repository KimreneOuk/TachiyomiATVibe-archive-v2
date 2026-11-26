"""Quick draft HTTP API: add pages, follow progress, save finished drafts. Loopback only."""
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from config import MAX_PAGE_BYTES
from quick_draft import downloads
from quick_draft.config import INFER_SIZE, DENOISE_SIGMA, MAX_ITEMS, OUTPUT_SUBFOLDER, UI_DIR
from quick_draft.draft_queue import DraftQueue
from quick_draft.store import ItemStore, SessionFull

WEBP = "image/webp"


def build_app(store: ItemStore | None = None, queue: DraftQueue | None = None) -> FastAPI:
    if store is None:
        store = ItemStore()
    if queue is None:
        queue = DraftQueue(store)
        queue.start()
    app = FastAPI(title="Quick draft", docs_url=None, redoc_url=None, openapi_url=None)
    app.state.store, app.state.queue = store, queue
    app.mount("/static", StaticFiles(directory=UI_DIR), name="static")

    def drafted(item_id: str):
        item = store.get(item_id)
        if item is None:
            raise HTTPException(status_code=404, detail="unknown page")
        if item.status != "done":
            raise HTTPException(status_code=409, detail=f"page is {item.status}, not drafted")
        return item

    @app.get("/")
    def index():
        return FileResponse(UI_DIR / "index.html")

    @app.get("/api/state")
    def state():
        return {"items": store.public(), "saturation": store.saturation, "busy": store.busy(),
                "engine": queue.status(), "maxItems": MAX_ITEMS,
                "recipe": f"Plain MCV2 \u00b7 infer size {INFER_SIZE} \u00b7 denoise {DENOISE_SIGMA}",
                "outputFolder": str(downloads.target_folder(OUTPUT_SUBFOLDER))}

    @app.post("/api/images")
    async def upload(request: Request):
        form = await request.form()
        added, rejected = [], []
        for upload in form.getlist("files"):
            name = getattr(upload, "filename", "") or "page"
            if not hasattr(upload, "read"):
                continue
            data = await upload.read()
            await upload.close()
            if not data:
                rejected.append({"name": name, "reason": "empty file"})
            elif len(data) > MAX_PAGE_BYTES:
                rejected.append({"name": name, "reason": f"larger than {MAX_PAGE_BYTES // 2**20} MB"})
            else:
                try:
                    item = await run_in_threadpool(store.add, name, data)
                except SessionFull as exc:
                    rejected.append({"name": name, "reason": str(exc)})
                except ValueError:
                    rejected.append({"name": name, "reason": "not a readable image"})
                else:
                    added.append(item.id)
        queue.wake()
        return {"added": added, "rejected": rejected}

    @app.delete("/api/items/{item_id}")
    def remove(item_id: str):
        if not store.remove(item_id):
            raise HTTPException(status_code=409, detail="unknown page, or still being drafted")
        return {"removed": item_id}

    @app.post("/api/clear")
    def clear():
        return {"removed": store.clear_finished()}

    @app.put("/api/saturation")
    async def set_saturation(request: Request):
        try:
            value = float((await request.json())["saturation"])
        except (KeyError, TypeError, ValueError):
            raise HTTPException(status_code=400, detail="saturation must be a number from 0 to 1")
        return {"saturation": store.set_saturation(value)}

    @app.get("/api/items/{item_id}/original")
    def original(item_id: str):
        item = store.get(item_id)
        if item is None:
            raise HTTPException(status_code=404, detail="unknown page")
        return Response(item.original, media_type=WEBP)

    @app.get("/api/items/{item_id}/thumb")
    def thumb(item_id: str, sat: float | None = None):
        item = drafted(item_id)
        use = store.saturation if sat is None else min(1.0, max(0.0, sat))
        return Response(store.thumbnail(item, use), media_type=WEBP)

    @app.get("/api/items/{item_id}/preview")
    def preview(item_id: str, sat: float | None = None):
        item = drafted(item_id)
        use = store.saturation if sat is None else min(1.0, max(0.0, sat))
        return Response(store.preview(item, use), media_type=WEBP)

    @app.post("/api/items/{item_id}/save")
    def save(item_id: str):
        item = drafted(item_id)
        path = downloads.save(store.final_png(item), Path(item.name).stem,
                              store.saturation, OUTPUT_SUBFOLDER)
        item.saved_path = str(path)
        return {"path": str(path)}

    @app.post("/api/save-all")
    def save_all():
        saved, failed = {}, {}
        for item in store.done():
            try:
                path = downloads.save(store.final_png(item), Path(item.name).stem,
                                      store.saturation, OUTPUT_SUBFOLDER)
            except OSError as exc:
                failed[item.id] = str(exc)
            else:
                item.saved_path = str(path)
                saved[item.id] = str(path)
        return {"saved": saved, "failed": failed}

    return app

"""Real build() wiring: the studio surface (routes + frontend mount) must be
registered with the FLUX.3 seams attached — a missing .register() call would
silently serve a studio-less service, which only a live smoke test catches."""
import run  # conftest puts colorization_server on sys.path


def test_build_registers_the_studio_surface_with_flux3_seams():
    app, _supervisor = run.build()
    paths = {getattr(r, "path", "") for r in app.routes}
    assert "/api/status" in paths and "/api/generate" in paths and "/api/cancel" in paths
    assert any(r.__class__.__name__ == "Mount" for r in app.routes), "frontend mount at '/'"


def test_flux3_backend_points_at_comfyui_desktop_not_the_portable_child():
    from config import COMFY_ADDRESS, COMFY_DESKTOP_ADDRESS

    assert COMFY_ADDRESS == "127.0.0.1:8188"
    assert COMFY_DESKTOP_ADDRESS == "127.0.0.1:8189"

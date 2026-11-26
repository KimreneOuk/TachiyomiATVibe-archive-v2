"""Schema conformance tests for ComfyUI workflow templates.
Validates node inputs, types, literals, and connections against ComfyUI /object_info.
"""
import json
import os
import pytest
import requests

from config import REFINE_WORKFLOW_FILE, WORKFLOW_FILE

LITERAL_TYPES = {"INT", "FLOAT", "STRING", "BOOLEAN"}


def declared(spec, name):
    for kind in ("required", "optional"):
        if name in spec.get("input", {}).get(kind, {}):
            return kind, spec["input"][kind][name]
    return None, None


def validate_workflow_schema(template: dict, info: dict, name: str = "workflow") -> list[str]:
    findings = []
    for node_id, node in template.items():
        class_type = node.get("class_type")
        spec = info.get(class_type)
        if spec is None:
            findings.append(f"[{name}:{node_id}] UNKNOWN CLASS {class_type!r}")
            continue
        for in_name, value in node.get("inputs", {}).items():
            kind, param = declared(spec, in_name)
            if kind is None:
                findings.append(
                    f"[{name}:{node_id}] {class_type}: input {in_name!r} is not in node schema"
                )
                continue
            if kind == "required" and value is None:
                findings.append(f"[{name}:{node_id}] {class_type}: required input {in_name!r} is null")
            if isinstance(value, list) and value and isinstance(value[0], str) and value[0] in template:
                source = template[value[0]]
                source_spec = info.get(source.get("class_type"))
                slot = value[1] if len(value) > 1 else 0
                produced = (
                    source_spec["output"][slot]
                    if source_spec and slot < len(source_spec.get("output", []))
                    else None
                )
                wanted = param[0] if isinstance(param, list) and param else param
                wanted_list = wanted if isinstance(wanted, list) else [wanted]
                if produced is None:
                    findings.append(
                        f"[{name}:{node_id}] {class_type}.{in_name} <- {value[0]} slot {slot}: no output"
                    )
                elif "*" not in wanted_list and produced not in wanted_list:
                    findings.append(
                        f"[{name}:{node_id}] {class_type}.{in_name} wants {wanted_list} but {value[0]}:{slot} is {produced}"
                    )
                continue

            # LoadImage.image takes any non-empty string filename uploaded at queue time
            if class_type == "LoadImage" and in_name == "image":
                if not isinstance(value, str) or not value.strip():
                    findings.append(f"[{name}:{node_id}] LoadImage.image must be non-empty string")
                continue

            dtype = param[0] if isinstance(param, list) and param else param
            if isinstance(dtype, list):
                if value not in dtype:
                    findings.append(
                        f"[{name}:{node_id}] {class_type}.{in_name} = {value!r} not in {len(dtype)} choices"
                    )
            elif dtype in LITERAL_TYPES:
                options = (
                    param[1]
                    if isinstance(param, list) and len(param) > 1 and isinstance(param[1], dict)
                    else {}
                )
                if dtype in ("INT", "FLOAT"):
                    low, high = options.get("min"), options.get("max")
                    if (low is not None and value < low) or (high is not None and value > high):
                        findings.append(
                            f"[{name}:{node_id}] {class_type}.{in_name} = {value!r} outside [{low}, {high}]"
                        )
                elif not isinstance(
                    value,
                    {"INT": int, "FLOAT": (int, float), "STRING": str, "BOOLEAN": bool}[dtype],
                ):
                    findings.append(
                        f"[{name}:{node_id}] {class_type}.{in_name} = {value!r} is not a {dtype}"
                    )

        for req_name in spec.get("input", {}).get("required", {}):
            if req_name not in node.get("inputs", {}):
                findings.append(
                    f"[{name}:{node_id}] {class_type}: REQUIRED input {req_name!r} is missing"
                )
    return findings


def test_workflows_match_comfy_schema():
    base_url = os.environ.get("CS_COMFY_SCHEMA_URL")
    if not base_url:
        pytest.skip("CS_COMFY_SCHEMA_URL not set; offline schema check skipped")

    resp = requests.get(f"{base_url.rstrip('/')}/object_info", timeout=30)
    resp.raise_for_status()
    info = resp.json()

    plain_wf = json.loads(WORKFLOW_FILE.read_text(encoding="utf-8"))
    refine_wf = json.loads(REFINE_WORKFLOW_FILE.read_text(encoding="utf-8"))

    errors = []
    errors.extend(validate_workflow_schema(plain_wf, info, "workflow_api_img2img"))
    errors.extend(validate_workflow_schema(refine_wf, info, "workflow_api_refine"))

    assert not errors, f"Workflow schema validation errors:\n" + "\n".join(errors)

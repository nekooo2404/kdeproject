from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from streamlit.testing.v1 import AppTest

from app import compatible_model_config, config_value


def test_streamlit_app_does_not_render_module_docstring() -> None:
    source = Path("app.py").read_text(encoding="utf-8")
    assert '"""Streamlit UI cho LocKDE' not in source
    assert "UI này giữ phần mô hình" not in source


def test_streamlit_config_helpers_tolerate_old_model_config_shape() -> None:
    old_config = SimpleNamespace(lambda_value=0.2)
    assert config_value(old_config, "bandwidth_scaling", "linear") == "linear"
    runtime_config = compatible_model_config(lambda_value=0.2, unknown_future_field="ignored")
    assert runtime_config.lambda_value == 0.2


def test_streamlit_prediction_workflow_renders_result() -> None:
    app = AppTest.from_file("app.py", default_timeout=60)
    app.run()
    assert not app.exception
    assert app.text_area[0].value == "coffee near Eiffel Tower and Paris old town"

    app.button[0].click().run()

    assert not app.exception
    rendered_subheaders = "\n".join(str(item.value) for item in app.subheader)
    metric_labels = [metric.label for metric in app.metric]
    metric_values = [metric.value for metric in app.metric]
    assert "Predicted cell" in metric_labels
    assert "FR" in metric_values
    assert "Location" in metric_labels
    assert "France" in metric_values
    assert "Top cells" in rendered_subheaders
    assert "Contributing terms" in rendered_subheaders

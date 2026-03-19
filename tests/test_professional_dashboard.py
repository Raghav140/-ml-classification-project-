from frontend.config.frontend_config import FrontendConfig


def test_frontend_api_endpoints_model_info_path():
    endpoints = FrontendConfig.API_ENDPOINTS
    assert endpoints.get("model_info") == "/model/info"


def test_frontend_basic_config_values():
    assert FrontendConfig.APP_NAME
    assert isinstance(FrontendConfig.PAGE_CONFIG, dict)

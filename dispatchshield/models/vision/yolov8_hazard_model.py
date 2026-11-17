from inference_sdk import InferenceHTTPClient, InferenceConfiguration

CLIENT = InferenceHTTPClient(
    api_url="https://serverless.roboflow.com",
    api_key="oHdrAbunGs5gPoiGCVEO"
).configure(InferenceConfiguration(
    api_key_transport="header"  # header-based auth (inference v1.5.0+)
))

result = CLIENT.infer(r"C:\Users\Hp\Downloads\fire.100.png", model_id="fire-and-smoke-ikpgn/1")
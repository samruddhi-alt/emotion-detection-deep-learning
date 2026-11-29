from app import app


def test_health_endpoint():
    client = app.test_client()
    response = client.get('/api/health')
    assert response.status_code == 200
    assert response.get_json()['status'] == 'ok'


def test_page_loads():
    client = app.test_client()
    response = client.get('/')
    assert response.status_code == 200


def test_predict_requires_image():
    client = app.test_client()
    response = client.post('/api/predict')
    assert response.status_code == 400

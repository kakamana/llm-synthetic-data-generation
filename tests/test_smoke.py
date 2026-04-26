from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_generate_endpoint():
    r = client.post("/generate", json={"schema_name": "ticket_4class", "n": 10, "label": "billing"})
    assert r.status_code == 200
    body = r.json()
    assert "samples" in body
    assert 0 <= body["quality_pass_rate"] <= 1


def test_seed_generator_deterministic():
    from synth_data_gen.data import make_seeds

    a = make_seeds(n_per_class=20, seed=42)
    b = make_seeds(n_per_class=20, seed=42)
    assert (a["text"].values == b["text"].values).all()


def test_validators_basic():
    from synth_data_gen.features import length_validator, schema_validator, language_validator

    assert length_validator("the invoice was double-billed, please help")
    assert not length_validator("ok")
    assert schema_validator("clean text")
    assert not schema_validator("with {{placeholder}} text")
    assert language_validator("the invoice is wrong on my statement")
    assert not language_validator("xxxx")

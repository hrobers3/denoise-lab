from denoiselab.pipeline import available_methods, denoise, evaluate


def test_available_methods_nonempty():
    methods = available_methods()
    assert "wiener" in methods
    assert "logmmse" in methods
    assert methods == sorted(methods)


def test_evaluate_returns_all_metrics(clean, noisy, sample_rate):
    scores = evaluate(clean, noisy, sample_rate)
    for key in ("snr", "segmental_snr", "si_sdr", "lsd", "stoi_proxy", "pesq_proxy"):
        assert key in scores
        assert isinstance(scores[key], float)


def test_denoise_then_evaluate(clean, noisy, sample_rate):
    est = denoise(noisy, sample_rate, method="wiener")
    scores = evaluate(clean, est, sample_rate)
    assert scores["segmental_snr"] > evaluate(clean, noisy, sample_rate)["segmental_snr"]

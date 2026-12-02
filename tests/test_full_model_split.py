import numpy as np

from scripts.report_full_model_split import split_errors


def test_split_matches_direct_gradient_errors():
    gradients = np.array([[2., 1., -1.], [0., -3., 2.], [1., 2., 1.], [3., -1., 0.]])
    reference = np.array([1., -2., 0.5])
    mean_gradient = gradients.mean(axis=0)
    cosine = mean_gradient @ reference / (np.linalg.norm(mean_gradient) * np.linalg.norm(reference))
    norm2 = np.square(gradients).sum(axis=1)
    dots = gradients @ reference
    reference_norm2 = reference @ reference

    for scale in (1., 0.4):
        result = split_errors(norm2, dots, reference_norm2, cosine, scale=scale)
        scaled = scale * gradients
        mean = scaled.mean(axis=0)
        batch_error = np.square(scaled - reference).sum(axis=1).mean()
        average_error = np.square(mean - reference).sum()
        scatter = np.square(scaled - mean).sum(axis=1).mean()
        np.testing.assert_allclose(
            [result["batch_error"], result["average_error"], result["scatter"],
             result["average_length_ratio"], result["scatter_share"]],
            [batch_error, average_error, scatter, np.linalg.norm(mean) / np.linalg.norm(reference),
             scatter / batch_error],
        )
        np.testing.assert_allclose(result["average_error"] + result["scatter"], result["batch_error"])

import numpy as np

from src.nn.architectures import (
    build_standard_network,
    build_residual_network
)


def test_architectures():
    rng = np.random.default_rng(42)

    standard = build_standard_network(
        input_dim=2,
        hidden_dim=10,
        num_classes=2,
        depth=3
    )

    residual = build_residual_network(
        input_dim=2,
        hidden_dim=10,
        residual_dim=5,
        num_classes=2,
        depth=3
    )

    # Initialize parameters
    theta_standard = standard.init_params(rng)
    theta_residual = residual.init_params(rng)

    # Verify depth
    assert len(standard.layers) == 3
    assert len(residual.layers) == 3

    # Verify parameter count
    assert theta_standard.size == 272
    assert theta_residual.size == 262

    # Generate 20 random samples
    X = rng.standard_normal((2, 20))

    # Forward prediction
    P_standard = standard.predict_proba(X, theta_standard)
    P_residual = residual.predict_proba(X, theta_residual)

    # Verify output dimensions
    assert P_standard.shape == (2, 20)
    assert P_residual.shape == (2, 20)

    # Verify probability distributions
    assert np.allclose(P_standard.sum(axis=0), 1)
    assert np.allclose(P_residual.sum(axis=0), 1)

    print("Standard parameters:", theta_standard.size)
    print("Residual parameters:", theta_residual.size)
    print("All architecture tests passed!")


if __name__ == "__main__":
    test_architectures()
import numpy as np


def kf_init(x_utm: float, y_utm: float, sigma_p0: float = 30.0) -> dict:
    """
    Initialise a 2-D Kalman Filter state at the given UTM position.

    State x = [easting, northing].
    Covariance P = sigma_p0^2 * I, expressing initial position uncertainty.

    Parameters
    ----------
    x_utm, y_utm : float
        Initial UTM easting / northing (metres).
    sigma_p0 : float
        1-sigma initial position uncertainty (metres).  Default 30 m.

    Returns
    -------
    dict with keys 'x' (np.ndarray [2]) and 'P' (np.ndarray [2, 2]).
    """
    return {
        "x": np.array([x_utm, y_utm], dtype=np.float64),
        "P": np.eye(2, dtype=np.float64) * sigma_p0 ** 2,
    }


def kf_predict(state: dict, sigma_q: float = 20.0) -> dict:
    """
    KF predict step using a random-walk process model (no explicit dt).

    The process noise Q = sigma_q^2 * I models the expected displacement
    between consecutive successful localisations.  A value of ~20 m covers
    typical inter-segment distances without being too tight.

    Parameters
    ----------
    state : dict
        Output of kf_init or kf_update.
    sigma_q : float
        Process noise std (metres).  Tune to ~expected displacement per step.

    Returns
    -------
    New state dict (predicted, before measurement).
    """
    Q = np.eye(2, dtype=np.float64) * sigma_q ** 2
    return {
        "x": state["x"].copy(),          # F = I for random walk
        "P": state["P"] + Q,
    }


def kf_predict_directed(state: dict, sigma_q: float, de: float, dn: float) -> dict:
    """
    KF predict with directional bias.
    Advances position by (de, dn) metres then adds isotropic random-walk noise.
    Equivalent to kf_predict when de=dn=0.
    """
    Q = np.eye(2, dtype=np.float64) * sigma_q ** 2
    return {
        "x": state["x"] + np.array([de, dn], dtype=np.float64),
        "P": state["P"] + Q,
    }


def kf_update(state: dict, z_utm: np.ndarray, sigma_r: float) -> dict:
    """
    KF update step given a 2-D UTM measurement.

    Parameters
    ----------
    state : dict
        Predicted state from kf_predict.
    z_utm : array-like [2]
        Measured [easting, northing] in metres.
    sigma_r : float
        1-sigma measurement noise (metres).  Derived from PnP quality via
        kf_pnp_sigma().

    Returns
    -------
    Updated state dict.
    """
    z = np.asarray(z_utm, dtype=np.float64)
    R = np.eye(2, dtype=np.float64) * sigma_r ** 2
    H = np.eye(2, dtype=np.float64)             # measurement directly observes position

    S = H @ state["P"] @ H.T + R               # innovation covariance
    K = state["P"] @ H.T @ np.linalg.inv(S)    # Kalman gain

    x_upd = state["x"] + K @ (z - H @ state["x"])
    P_upd = (np.eye(2, dtype=np.float64) - K @ H) @ state["P"]
    return {"x": x_upd, "P": P_upd}


def kf_pnp_sigma(res: dict, scale: float = 3.0,
                 sigma_min: float = 2.0, sigma_max: float = 50.0) -> float:
    """
    Map PnP result quality metrics to a 1-sigma position uncertainty (metres).

    Formula:  sigma = scale * rmse_px / sqrt(inliers)

    A high RMSE or few inliers → large sigma → the KF down-weights this
    measurement and relies more on the predicted (smoothed) position.

    Parameters
    ----------
    res : dict
        Localization result from engine.run().
    scale : float
        Tuning constant that relates pixel RMSE to metres.  Default 3.0.
    sigma_min, sigma_max : float
        Clipping bounds (metres).

    Returns
    -------
    float  (measurement noise std in metres)
    """
    rmse    = float(res.get("reproj_rmse_px", 20.0))
    inliers = max(int(res.get("inliers", 1)), 1)
    sigma   = scale * rmse / np.sqrt(inliers)
    return float(np.clip(sigma, sigma_min, sigma_max))

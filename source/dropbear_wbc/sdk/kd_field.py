"""Motion-mode field kd vs IdealPD plant kd (``kd_field`` / ``kd_sim`` / ``kd_side``; CONTRACTS 6.9, items 196, 199).

Two different numbers are both called "kd" in this repository:

* ``kd_field`` -- the value carried in the MIT motion-mode kd field of every ``LowCmd`` (RMD PROTO_V39 / CEM V4.4:
  0..``KD_FIELD_MAX`` = 5). This is what the deploy runner, the HAL and the motor firmware see. It is the
  :data:`dropbear_wbc.robots.hw_motor_specs.HW_GAINS` value of a joint.
* ``kd_sim`` -- the damping the training / sim2sim plant applies at the joint output (Isaac IdealPD / DatasheetMotor
  ``damping``, Newton plant). With ``kd_side="output"`` (the default) ``kd_sim == kd_field``; with
  ``kd_side="motor"`` the firmware multiplies by motor speed, so ``kd_sim = kd_field * gear_ratio`` (notes/13 T5).

The legacy ``motors.DEFAULT_KD`` table (knees 12) is IdealPD plant damping and is NOT wire-legal; the wire must
always carry ``kd_field``. This module converts between the two, writes / parses the sidecar kd block and gives the
fail-closed wire check (:func:`check_wire_kd`). numpy only; the motor map (gear ratios) is imported lazily.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from . import motors

KD_CONTRACT = "dropbear-kd-field-v1"
"""Value of the sidecar ``kd_contract`` key written by :func:`export_kd_block`."""
KD_FIELD_MAX: float = motors.MOTION_MODE_KD_MAX
"""Largest kd the MIT motion-mode field can carry (equals ``MOTION_MODE_LIMITS["kd_max"]`` and
``hal_guard.MIT_MAX_FIELD_KD``; a test pins all three)."""
KD_SIDES: tuple[str, ...] = ("output", "motor")
DEFAULT_KD_MAP = "user_2026_09_25"
"""Motor map used for gear ratios when the caller names none (the ``make_hw_motor_groups`` default)."""
_REL_TOL = 1e-6


class WireKdError(ValueError):
    """A kd vector bound for the wire (LowCmd / HAL) is not a motion-mode field value."""


def normalize_kd_side(kd_side: str | None = None) -> str:
    """``None`` / empty -> ``hw_motor_specs.DEFAULT_KD_SIDE``; anything outside :data:`KD_SIDES` raises."""
    from ..robots.hw_motor_specs import normalize_kd_side as _norm

    return _norm(kd_side)


def gear_ratios(joint_names: Sequence[str] = motors.MOTOR_NAMES, map_name: str | None = None) -> np.ndarray:
    """Per-joint gear ratio N of ``map_name`` (default :data:`DEFAULT_KD_MAP`) in ``joint_names`` order."""
    from ..robots.hw_motor_specs import joint_hw_params

    params = joint_hw_params(map_name or DEFAULT_KD_MAP)
    missing = [j for j in joint_names if j not in params]
    if missing:
        raise KeyError(f"motor map {map_name or DEFAULT_KD_MAP!r} has no gear ratio for {missing}")
    return np.asarray([float(params[j]["gear_ratio"]) for j in joint_names], dtype=float)


def _vec(values: Any, n: int | None, what: str) -> np.ndarray:
    arr = np.asarray(values, dtype=float).reshape(-1)
    if n is not None and arr.shape[0] != n:
        raise ValueError(f"{what}: expected {n} values, got {arr.shape[0]}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{what}: non-finite values {arr.tolist()}")
    return arr


def kd_sim_from_kd_field(kd_field: Any, gear_ratio: Any, kd_side: str | None = None) -> np.ndarray:
    """Vector form of ``hw_motor_specs.kd_sim_from_field``: ``output`` -> identity, ``motor`` -> ``kd_field * N``."""
    side = normalize_kd_side(kd_side)
    kd = np.asarray(kd_field, dtype=float).reshape(-1)
    if side == "output":
        return kd.copy()
    return kd * np.broadcast_to(np.asarray(gear_ratio, dtype=float).reshape(-1), kd.shape)


def kd_field_from_kd_sim(kd_sim: Any, gear_ratio: Any, kd_side: str | None = None) -> np.ndarray:
    """Inverse of :func:`kd_sim_from_kd_field`: ``output`` -> identity, ``motor`` -> ``kd_sim / N`` (unclipped)."""
    side = normalize_kd_side(kd_side)
    kd = np.asarray(kd_sim, dtype=float).reshape(-1)
    if side == "output":
        return kd.copy()
    n = np.broadcast_to(np.asarray(gear_ratio, dtype=float).reshape(-1), kd.shape)
    if np.any(n <= 0.0):
        raise ValueError(f"gear ratios must be > 0, got {n.tolist()}")
    return kd / n


def check_wire_kd(kd: Any, joint_names: Sequence[str] | None = None, *, what: str = "kd",
                  gear_ratio: Any = None) -> np.ndarray:
    """Fail closed unless every entry is a motion-mode field kd: finite and in ``[0, KD_FIELD_MAX]``.

    Returns the vector as float64. The error names each offending joint and, when ``gear_ratio`` is given and
    ``value / N`` would fit, says the value looks like an un-converted motor-side ``kd_sim``."""
    arr = np.asarray(kd, dtype=float).reshape(-1)
    names = list(joint_names) if joint_names is not None else [f"[{i}]" for i in range(arr.shape[0])]
    if len(names) != arr.shape[0]:
        raise ValueError(f"{what}: {arr.shape[0]} values for {len(names)} joints")
    bad = [i for i in range(arr.shape[0]) if not np.isfinite(arr[i]) or arr[i] < 0.0 or arr[i] > KD_FIELD_MAX]
    if bad:
        n = None if gear_ratio is None else np.broadcast_to(np.asarray(gear_ratio, float).reshape(-1), arr.shape)
        parts = []
        for i in bad:
            hint = ""
            if n is not None and np.isfinite(arr[i]) and arr[i] > KD_FIELD_MAX and arr[i] / n[i] <= KD_FIELD_MAX:
                hint = f" (looks like motor-side kd_sim; kd_field = {arr[i]:g}/{n[i]:g} = {arr[i] / n[i]:.4g})"
            elif np.isfinite(arr[i]) and arr[i] > KD_FIELD_MAX:
                hint = " (IdealPD plant damping such as motors.DEFAULT_KD, not a motion-mode field value)"
            parts.append(f"{names[i]}={arr[i]:g}{hint}")
        raise WireKdError(f"{what}: wire kd must be motion-mode field kd in [0, {KD_FIELD_MAX:g}]; "
                          f"got {', '.join(parts)}")
    return arr


@dataclass(frozen=True)
class KdGains:
    """Per-joint kd in both domains for one joint list (policy order or SDK order).

    ``kd_field`` is always wire-legal (checked in ``__post_init__``); ``kd_sim`` is what the plant applies.
    ``source`` is ``"explicit"`` (sidecar kd block), ``"field"`` / ``"sim"`` (built in code) or
    ``"legacy_joint_damping"`` (pre-0171 sidecar). ``diagnostics`` lists every joint whose field value was clamped."""

    joint_names: tuple[str, ...]
    kd_field: np.ndarray
    kd_sim: np.ndarray
    kd_side: str
    gear_ratio: np.ndarray
    source: str = "field"
    diagnostics: tuple[dict, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        n = len(self.joint_names)
        for nm in ("kd_field", "kd_sim", "gear_ratio"):
            if np.asarray(getattr(self, nm)).reshape(-1).shape[0] != n:
                raise ValueError(f"KdGains.{nm}: expected {n} values")
        check_wire_kd(self.kd_field, self.joint_names, what="KdGains.kd_field", gear_ratio=self.gear_ratio)

    @property
    def wire_kd(self) -> np.ndarray:
        """The vector to put in ``LowCmd.motor.kd`` (re-checked, a copy)."""
        return check_wire_kd(self.kd_field, self.joint_names, what="wire kd").copy()

    @property
    def plant_kd(self) -> np.ndarray:
        """The vector a sim plant (Isaac IdealPD, Newton) applies at the joint output (a copy)."""
        return np.asarray(self.kd_sim, float).copy()

    @property
    def clamped(self) -> bool:
        return bool(self.diagnostics)


def kd_gains_from_field(joint_names: Sequence[str], kd_field: Any, kd_side: str | None = None, *,
                        map_name: str | None = None, gear_ratio: Any = None) -> KdGains:
    """Build from wire/field values (e.g. ``HW_GAINS``); field > 5 raises :class:`WireKdError`."""
    names = tuple(joint_names)
    side = normalize_kd_side(kd_side)
    n = gear_ratios(names, map_name) if gear_ratio is None else _vec(gear_ratio, len(names), "gear_ratio")
    kf = check_wire_kd(_vec(kd_field, len(names), "kd_field"), names, what="kd_field", gear_ratio=n)
    return KdGains(names, kf, kd_sim_from_kd_field(kf, n, side), side, n, "field")


def kd_gains_from_sim(joint_names: Sequence[str], kd_sim: Any, kd_side: str | None = None, *,
                      map_name: str | None = None, gear_ratio: Any = None, clamp: bool = False,
                      source: str = "sim") -> KdGains:
    """Build from plant damping (Isaac ``joint_damping``, IdealPD).

    ``kd_field = kd_field_from_kd_sim(kd_sim)``. If that exceeds :data:`KD_FIELD_MAX`, ``clamp=False`` raises
    :class:`WireKdError` (fail closed); ``clamp=True`` clips the field value, keeps ``kd_sim`` as given and records one
    diagnostic per joint with the damping ratio the wire can reach (``kd_field * N_side / kd_sim``)."""
    names = tuple(joint_names)
    side = normalize_kd_side(kd_side)
    n = gear_ratios(names, map_name) if gear_ratio is None else _vec(gear_ratio, len(names), "gear_ratio")
    ks = _vec(kd_sim, len(names), "kd_sim")
    if np.any(ks < 0.0):
        raise ValueError(f"kd_sim must be >= 0, got {ks.tolist()}")
    kf = kd_field_from_kd_sim(ks, n, side)
    diags: list[dict] = []
    if np.any(kf > KD_FIELD_MAX):
        if not clamp:
            check_wire_kd(kf, names, what=f"kd_field from kd_sim (kd_side={side!r})", gear_ratio=n)
        for i in np.flatnonzero(kf > KD_FIELD_MAX):
            reach = float(kd_sim_from_kd_field([KD_FIELD_MAX], [n[i]], side)[0])
            diags.append({"name": names[i], "kd_sim": float(ks[i]), "kd_field_unclipped": float(kf[i]),
                          "kd_field": KD_FIELD_MAX, "kd_side": side, "gear_ratio": float(n[i]),
                          "plant_damping_ratio_on_wire": reach / float(ks[i])})
        kf = np.minimum(kf, KD_FIELD_MAX)
    return KdGains(names, kf, ks.copy(), side, n, source, tuple(diags))


def export_kd_block(gains: KdGains) -> dict[str, Any]:
    """Sidecar keys for :data:`KD_CONTRACT`. ``joint_damping`` (the pre-0171 key every loader reads as the wire kd)
    is written as ``kd_field``, so an old loader still sends the field value; ``kd_sim`` carries the plant damping."""
    return {
        "kd_contract": KD_CONTRACT,
        "kd_side": gains.kd_side,
        "kd_field": [float(v) for v in gains.kd_field],
        "kd_sim": [float(v) for v in gains.kd_sim],
        "kd_gear_ratio": [float(v) for v in gains.gear_ratio],
        "kd_field_max": KD_FIELD_MAX,
        "joint_damping": [float(v) for v in gains.kd_field],
        **({"kd_field_clamped": [dict(d) for d in gains.diagnostics]} if gains.diagnostics else {}),
    }


def sidecar_kd_fields(joint_names: Sequence[str], kd_sim: Any, *, profile: str | None = None,
                      kd_side: str | None = None, map_name: str | None = None) -> dict[str, Any]:
    """Exporter helper: live plant damping (``robot.data.joint_damping`` + explicit overlay) -> sidecar kd block.

    ``kd_side`` / ``map_name`` default to the actuator profile's (``HW_PROFILE_OPTIONS[profile]["kd_side"]``,
    ``HW_PROFILE_MAPS[profile]``). Field values above the ceiling (legacy plants, knees 12) are clamped and listed
    under ``kd_field_clamped`` instead of failing the export; the deploy loader reports them again."""
    from ..robots.hw_motor_specs import HW_PROFILE_MAPS, HW_PROFILE_OPTIONS

    if kd_side is None and profile:
        kd_side = (HW_PROFILE_OPTIONS.get(profile) or {}).get("kd_side")
    if map_name is None and profile:
        map_name = HW_PROFILE_MAPS.get(profile)
    gains = kd_gains_from_sim(joint_names, kd_sim, kd_side, map_name=map_name, clamp=True, source="sim")
    out = export_kd_block(gains)
    out["kd_map"] = map_name or DEFAULT_KD_MAP
    return out


def parse_kd_block(d: Mapping[str, Any], joint_names: Sequence[str], *, legacy_key: str = "joint_damping",
                   map_name: str | None = None, strict: bool = False, source_name: str = "sidecar") -> KdGains:
    """Read the kd block of a sidecar or deploy.yaml.

    * With ``kd_field`` (0171+ exports): the field vector must be wire-legal (else :class:`WireKdError`, never
      clamped), ``kd_sim`` must equal its conversion under ``kd_side``, and ``joint_damping`` (if present) must
      equal ``kd_field``.
    * Legacy (only ``joint_damping``): read as plant damping ``kd_sim`` and converted. Field values above
      :data:`KD_FIELD_MAX` are clamped with diagnostics (pre-0171 behaviour, item 156), or rejected when
      ``strict=True``."""
    names = tuple(joint_names)
    n_j = len(names)
    side = normalize_kd_side(d.get("kd_side"))
    gmap = map_name or d.get("kd_map")
    if d.get("kd_gear_ratio") is not None:
        n = _vec(d["kd_gear_ratio"], n_j, "kd_gear_ratio")
    elif side == "motor":
        n = gear_ratios(names, gmap)
    else:
        try:
            n = gear_ratios(names, gmap)
        except KeyError:  # not every joint list is a motor-map list; output side never multiplies
            n = np.ones(n_j)
    if d.get("kd_field") is not None:
        kf = check_wire_kd(_vec(d["kd_field"], n_j, "kd_field"), names, what=f"{source_name} kd_field", gear_ratio=n)
        expect = kd_sim_from_kd_field(kf, n, side)
        clamped = {str(x.get("name")): dict(x) for x in (d.get("kd_field_clamped") or [])}
        diags: list[dict] = []
        if d.get("kd_sim") is not None:
            ks = _vec(d["kd_sim"], n_j, "kd_sim")
            bad = []
            for i in range(n_j):
                if np.isclose(ks[i], expect[i], rtol=_REL_TOL, atol=1e-9):
                    continue
                # exporter-declared clamp: the plant damping is above what the field can reach (legacy knees 12)
                if names[i] in clamped and np.isclose(kf[i], KD_FIELD_MAX) and ks[i] > expect[i]:
                    diags.append(clamped[names[i]])
                    continue
                bad.append(f"{names[i]} kd_sim {ks[i]:g} != {expect[i]:g}")
            if bad:
                raise ValueError(f"{source_name} kd_sim disagrees with kd_field under kd_side={side!r}: {', '.join(bad)}")
            if diags and strict:
                raise WireKdError(f"{source_name} kd_field was clamped below the trained plant damping (strict): "
                                  + ", ".join(f"{x.get('name')} kd_sim {x.get('kd_sim')}" for x in diags))
        else:
            ks = expect
        if d.get(legacy_key) is not None:
            jd = _vec(d[legacy_key], n_j, legacy_key)
            if not np.allclose(jd, kf, rtol=_REL_TOL, atol=1e-9):
                raise ValueError(f"{source_name} {legacy_key} {jd.tolist()} != kd_field {kf.tolist()} "
                                 f"({legacy_key} must carry the wire value)")
        return KdGains(names, kf, ks, side, n, "explicit", tuple(diags))
    if d.get(legacy_key) is None:
        raise ValueError(f"{source_name} has neither kd_field nor {legacy_key}")
    return kd_gains_from_sim(names, d[legacy_key], side, gear_ratio=n, clamp=not strict,
                             source=f"legacy_{legacy_key}")


def plant_kd_from_wire(kd_wire: Any, gear_ratio: Any, kd_side: str | None = None, *,
                       over_field: str = "pass") -> tuple[np.ndarray, int]:
    """Sim plant (Newton bridge) side of a received LowCmd: field kd -> joint-output damping.

    ``over_field`` mirrors the HAL policy for kd > :data:`KD_FIELD_MAX`: ``"reject"`` raises :class:`WireKdError`,
    ``"clamp"`` clips, ``"pass"`` (pre-0171 behaviour) applies it unchanged. Returns ``(kd_plant, n_over)``."""
    if over_field not in ("pass", "clamp", "reject"):
        raise ValueError(f"over_field must be pass|clamp|reject, got {over_field!r}")
    kd = np.asarray(kd_wire, dtype=float).reshape(-1)
    over = int(np.count_nonzero(~np.isfinite(kd) | (kd > KD_FIELD_MAX) | (kd < 0.0)))
    if over and over_field == "reject":
        check_wire_kd(kd, what="LowCmd.kd", gear_ratio=gear_ratio)
    if over and over_field == "clamp":
        kd = np.clip(np.nan_to_num(kd, nan=0.0), 0.0, KD_FIELD_MAX)
    return kd_sim_from_kd_field(kd, gear_ratio, kd_side), over


def damping_ratio_error(kd_sim_trained: Any, kd_field_wire: Any, gear_ratio: Any, kd_side: str | None = None
                        ) -> np.ndarray:
    """Relative plant-damping error ``(kd_sim(wire) - kd_sim_trained) / kd_sim_trained`` when the wire carries
    ``kd_field_wire`` but the policy was trained on ``kd_sim_trained`` (0 = exact; -0.58 = knees 12 -> 5)."""
    ks = np.asarray(kd_sim_trained, float).reshape(-1)
    got = kd_sim_from_kd_field(kd_field_wire, gear_ratio, kd_side)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(ks > 0.0, (got - ks) / np.where(ks > 0.0, ks, 1.0), 0.0)


__all__ = [
    "DEFAULT_KD_MAP", "KD_CONTRACT", "KD_FIELD_MAX", "KD_SIDES", "KdGains", "WireKdError", "check_wire_kd",
    "damping_ratio_error", "export_kd_block", "gear_ratios", "kd_field_from_kd_sim", "kd_gains_from_field",
    "kd_gains_from_sim", "kd_sim_from_kd_field", "normalize_kd_side", "parse_kd_block", "plant_kd_from_wire",
    "sidecar_kd_fields",
]

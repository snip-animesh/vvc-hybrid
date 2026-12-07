"""
envs/devices.py — sizes, buses and OpenDSS commands of the added DERs (Animesh)
================================================================================
Device NAMES must match common/spec.py (FEEDER_DEVICES). This file adds the
details for each name. Change a size here freely (and log it in CHANGELOG.txt);
change a name or a bus only together with spec.py.

All buses below are 3-phase 4.16 kV buses (checked in OpenDSS).
"""

DEVICES = {
    "13": {
        # PV: pmpp = panel rating (kW), kva = inverter rating (kVA)
        "pv": {
            "pv675": dict(bus="675", kv=4.16, pmpp=1000.0, kva=1200.0),
        },
        # battery: kw_rated = max charge/discharge power, kwh_rated = energy capacity E
        "ess": {
            "ess671": dict(bus="671", kv=4.16, kw_rated=300.0, kva=360.0, kwh_rated=1200.0),
        },
        # diesel: kw_max = max output
        "dg": {
            "dg680": dict(bus="680", kv=4.16, kw_max=400.0, kva=500.0),
        },
    },
    "123": {
        "pv": {
            "pv48":  dict(bus="48",  kv=4.16, pmpp=500.0, kva=600.0),
            "pv65":  dict(bus="65",  kv=4.16, pmpp=500.0, kva=600.0),
            "pv108": dict(bus="108", kv=4.16, pmpp=500.0, kva=600.0),
        },
        "ess": {
            "ess49": dict(bus="49", kv=4.16, kw_rated=300.0, kva=360.0, kwh_rated=1200.0),
            "ess76": dict(bus="76", kv=4.16, kw_rated=300.0, kva=360.0, kwh_rated=1200.0),
        },
        "dg": {
            "dg66": dict(bus="66", kv=4.16, kw_max=500.0, kva=625.0),
        },
    },
}


def pv_command(name: str, d: dict) -> str:
    # %cutin/%cutout = 0.1: the default (20%) switches the inverter OFF below 20%
    # of its rating, which would wipe out morning/evening solar (tested).
    return (f"New PVSystem.{name} phases=3 bus1={d['bus']} kV={d['kv']} "
            f"kVA={d['kva']} Pmpp={d['pmpp']} irradiance=1 %Pmpp=100 pf=1 "
            f"%cutin=0.1 %cutout=0.1")


def ess_command(name: str, d: dict) -> str:
    # dispmode=external: we set kW ourselves. %reserve=0 and %IdlingkW=0:
    # Python tracks SOC and its limits, so OpenDSS must not interfere.
    return (f"New Storage.{name} phases=3 bus1={d['bus']} kV={d['kv']} "
            f"kWrated={d['kw_rated']} kVA={d['kva']} kWhrated={d['kwh_rated']} "
            f"%stored=50 %reserve=0 %IdlingkW=0 dispmode=external")


def dg_command(name: str, d: dict) -> str:
    return (f"New Generator.{name} phases=3 bus1={d['bus']} kV={d['kv']} "
            f"kW=0 kVA={d['kva']} pf=1 model=1")


def all_commands(feeder: str):
    """Every OpenDSS 'New ...' line for one feeder, PV first, then ESS, then DG."""
    dev = DEVICES[str(feeder)]
    cmds = [pv_command(n, d) for n, d in dev["pv"].items()]
    cmds += [ess_command(n, d) for n, d in dev["ess"].items()]
    cmds += [dg_command(n, d) for n, d in dev["dg"].items()]
    return cmds

"""A private ETABS: started for one task and closed after it.

An ETABS the user has open is never attached to: ``SDT_ETABS_PID`` pins the one started here.
"""
from __future__ import annotations

import os
import subprocess
import time
from contextlib import contextmanager


@contextmanager
def private_etabs(model_path: str | None = None):
    """Yield an sdt ``ETABSConnector`` on a new ETABS (N-mm), with ``model_path`` open."""
    import etabs_api.core.connection as cn

    program = os.environ.get("ETABS_PROGRAM_PATH", cn.DEFAULT_ETABS_PROGRAM_PATH)
    if not os.path.exists(program):
        raise FileNotFoundError(f"ETABS not found at {program!r}; set ETABS_PROGRAM_PATH.")
    before = set(cn._etabs_process_ids())
    etabs = cn.etabs_helper().CreateObject(program)
    etabs.ApplicationStart()
    new = sorted(set(cn._etabs_process_ids()) - before)
    if len(new) != 1:
        raise RuntimeError(f"Could not tell the new ETABS from the others: {new}")
    pid = new[0]
    os.environ["SDT_ETABS_PID"] = str(pid)
    try:
        connector = cn.ETABSConnector()
        connector.etabs_object, connector.sap_model = etabs, etabs.SapModel
        connector.is_connected = True
        if model_path:
            path = os.path.normpath(os.path.abspath(model_path))
            opened = connector.sap_model.File.OpenFile(path)
            if (opened[-1] if isinstance(opened, (list, tuple)) else opened) != 0:
                raise RuntimeError(f"ETABS could not open {path}")
        cn.use_working_units(connector.sap_model)
        yield connector
    finally:
        os.environ.pop("SDT_ETABS_PID", None)
        _close(etabs, pid, cn._etabs_process_ids)


def _close(etabs, pid: int, running) -> None:
    try:
        etabs.ApplicationExit(False)
    except Exception:  # noqa: BLE001 - its process is ended below in any case
        pass
    for _ in range(40):
        if pid not in running():
            return
        time.sleep(0.5)
    subprocess.run(["taskkill", "/PID", str(pid), "/F"], capture_output=True, check=False)

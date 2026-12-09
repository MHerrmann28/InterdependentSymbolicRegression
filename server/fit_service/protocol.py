"""
Message protocol between FitService (API process) and fit_worker (worker process).

job_q  (service -> worker): (job_id, points_ind, points_dep), or None to shut down
done_q (worker -> service): (job_id, state, payload)
    state "running": payload None
    state "done":    payload dict matching FitResponse
    state "failed":  payload error text (traceback)
The worker announces it is ready with (READY_MESSAGE_ID, "ready", None).
"""

READY_MESSAGE_ID = "__ready__"

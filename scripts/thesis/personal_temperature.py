"""Personal temperature actually used by R3, test phase.

For every user with a test target: sigma_u = population std of the scores of the top 200 eligible
items, tau_u = max(sigma_u, 0.05) (t = 1). Next to it, the training temperature tau used by R0-R2
and the effective number of candidates 1 / sum(pi^2) of the two weightings on the same 200
candidates. No selection, no metric, no ranking saved.

Outputs: personal_temperature/temperature_per_seed.tsv, temperature_means.tsv.

    python -m scripts.thesis.personal_temperature --run RUN [--datasets ...]
"""
import numpy as np
import torch

from scripts.thesis import cases as C

pd = C.pd
BLOCK = "personal_temperature"


@torch.no_grad()
def temperature(context, job):
    case = C.Case(context, job)
    sigma = np.zeros(case.n_users)
    n_tau = np.zeros(case.n_users)
    n_tau_u = np.zeros(case.n_users)
    for begin, ids, u, eligible, top, baseline in case.blocks():
        values = top.values.double()
        s = values.std(1, unbiased=False)
        sigma[ids] = s.numpy()
        n_tau[ids] = (1 / (values / job["tau"]).softmax(1).square().sum(1)).numpy()
        n_tau_u[ids] = (1 / (values / s.clamp_min(0.05)[:, None]).softmax(1).square().sum(1)).numpy()
    s = sigma[case.valid]
    tau_u = np.maximum(s, 0.05)
    print("DONE", job["group"], job["model"], job["seed"], flush=True)
    return dict(**C.job_key(job), users=len(case.valid), tau=job["tau"],
                tau_u_mean=tau_u.mean(), tau_u_median=np.median(tau_u),
                tau_u_p10=np.quantile(tau_u, .1), tau_u_p90=np.quantile(tau_u, .9),
                share_at_floor=(s < 0.05).mean(), share_tau_u_below_tau=(tau_u < job["tau"]).mean(),
                effective_candidates_tau=n_tau[case.valid].mean(),
                effective_candidates_tau_u=n_tau_u[case.valid].mean())


def main(argv=None):
    args = C.parser(__doc__).parse_args(argv)
    context, jobs, out = C.setup(args, BLOCK)
    frame = pd.DataFrame(C.run_jobs(temperature, context, jobs, args.workers))
    assert len(frame) == len(jobs)
    C.write_tsv(frame, out / "temperature_per_seed.tsv")
    means = frame.drop(columns="seed").groupby(["group", "model"], as_index=False).mean()
    C.write_tsv(means, out / "temperature_means.tsv")
    print(means.to_string(), flush=True)


if __name__ == "__main__":
    main()

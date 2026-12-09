# A/B profile-aware sampling

The A/B generator uses an immutable profile code in every newly generated
short seed:

```text
A/B + 3 uppercase Base36 profile characters + 13 uppercase Base36 random characters
```

The total length is 17 characters. `A` is static shape and `B` is dynamic
shape. A profile code is never reused; changing category scope, weights,
dtype weights, or parameter policy requires a new code. The profile is shipped
with the client, so a user can replay one seed without supplying another
version or profile file.

Profile `001` currently applies the following selection hierarchy for local A/B generation:

```text
catalog 2 targets -> positive category weights -> category
                 -> uniform display_name -> uniform target/overload
```

The catalog remains the single source of the 975 target identities. The
profile only filters it by positive `category_weights` and optional exact
`excluded_targets`; it does not maintain a backend allowlist. Backend support
is observed during execution and reported separately.

The A/B dtype policy is a weighted legal-domain policy. A family supplies the
legal dtype domain, and profile `001` supplies the default weights. An explicit
per-seed dtype distribution remains an intentional test override. E/F keeps
its historical dtype and seed behavior.

The server should classify the seed at claim and execution boundaries. A
client that lacks the protocol or profile must receive a structured
`unsupported_seed_protocol`, `unsupported_seed_profile`, or
`client_version_too_old` result; the task must not execute or upload.

Retest clients send a `seed_capabilities` object with both requests. Its
stable shape is:

```json
{
  "client_version": "0.10.0",
  "protocols": {"EF": 1, "AB": 1},
  "profiles": {
    "000": {"version": 0, "digest": "<64 hex characters>"},
    "001": {"version": 1, "digest": "<64 hex characters>"}
  }
}
```

The server filters incompatible tasks before leasing them. If a claim has no
compatible task, it returns `seed_compatibility.claimable=false` and rejection
counts instead of treating the situation as a backend failure. Completion
checks the same requirement again; an incompatible client cannot execute,
upload, or complete the task. Clients predating this field are treated as
E/F-only, preserving old E/F replay while making A/B incompatibility explicit.

The 27-character A/B format emitted during development remains read-only
legacy compatibility and maps to profile `000`. It is not emitted by the
profile-aware CLI path.
The current production staged Fuzz path remains on legacy profile `000` until an
A/B-to-CaseBundle adapter is enabled. The server therefore rejects selecting
`001` as the production profile instead of silently saving it while continuing
to generate E/F seeds.

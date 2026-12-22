# Reporting a security issue

Miqos is pre-alpha. There is no supported stable release yet. Report
issues against a specific commit and include the Windows version, build
mode, affected component, expected behavior and observed impact.

Use **Security → Report a vulnerability** on GitHub if the repository
offers [private vulnerability reporting](https://docs.github.com/en/code-security/security-advisories/guidance-on-reporting-and-writing-information-about-vulnerabilities/privately-reporting-a-security-vulnerability).
If the option is unavailable, open a public issue asking for a private
reporting channel. Withhold vulnerability details until a private channel
is established. No response-time commitment is in place.

Use minimal synthetic inputs. Keep model files, prompts, outputs, user
paths, machine identifiers, private keys, access tokens, profile stores,
raw benchmark folders and crash dumps out of public reports. Redact
diagnostics and revoke any exposed credentials through their provider.

## Running locally

* Use trusted model sources and verified packages. Metadata inspection,
  file hashes and worker resource limits cannot make arbitrary native
  inputs safe. Keep the engine directory under your control.
* Start with passive discovery and the offline build. A live probe can
  wake a GPU. Leave memory for Windows and other applications.
* Arguments can appear in shell history and process listings. For local
  text, prefer a private UTF-8 prompt file outside the repository.
  Quick and Deep can repeat a request locally. Protected calibration
  records belong to the current Windows account.
* Review scripts and [optional local hooks](docs/recovery.md) before
  enabling them. External comparison tools may start local servers.
  Never upload a build directory or use it as a public release archive.

# Security policy

## Supported versions

Security fixes are applied to the latest released version of `bugcrop`.

## Reporting a vulnerability

Please **do not open a public issue** for security problems.

Report them privately through GitHub:
[Report a vulnerability](https://github.com/JonatasCortes/bugcrop/security/advisories/new).

Please include a description of the problem, the steps to reproduce it and the versions
affected. You will receive an answer within 7 days. Once the issue is confirmed, a fix is
released as soon as possible and the advisory is published with credit to the reporter,
unless you prefer to remain anonymous.

## Scope

Relevant reports include, for example:

- crafted image files that cause code execution or excessive resource use beyond the
  protections of Pillow;
- model downloads that could be tampered with despite checksum verification;
- unsafe handling of file paths when saving results.

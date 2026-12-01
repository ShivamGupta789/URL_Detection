# vendor/

`linux-x86_64/libgomp.so.1` is GCC's OpenMP runtime, which LightGBM's Linux library links
against. Most Linux systems have it (the Dockerfile installs `libgomp1`), but Vercel's
serverless Python runtime does not. When the system copy is missing, `phishguard/models.py`
loads this one before LightGBM is imported. Nothing uses it on macOS, Windows or in Docker.

| | |
|---|---|
| Package | `libgomp-11.5.0-5.amzn2023.0.5.x86_64.rpm` (Amazon Linux 2023, the OS Vercel functions run on) |
| Source | `https://cdn.amazonlinux.com/al2023/blobstore/1fce4dbe…2ac4/` |
| RPM sha256 | `1fce4dbe2635d1e2b8d037bc614b631dc25453914132f95cfaaf4165158e2ac4` (matches the repository index) |
| File sha256 | `d5320d5bb017d1b246fff2167972c5c929a8f29b325d69e7fced3aa249368924` |
| Licence | GPL-3.0 with the GCC Runtime Library Exception, which allows redistributing it with other programs |

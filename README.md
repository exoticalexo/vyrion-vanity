# vyrion-vanity

Fast multithreaded **CPU + NVIDIA CUDA GPU** vanity address generator for the [Vyrion](https://github.com/VyrionNet/Vyrion) (`VYRN`) network.

Matches Vyrion's exact native wallet key derivation:

```
seed (32 bytes, OS CSPRNG)
  -> child_seed = SHA-512(seed || "vyrion" || uint32_be(0))[:32]
  -> Ed25519 public key
  -> addr_hash = SHA-256(pubkey)[:20]
  -> Base58Check(version || addr_hash)
```

## Features

- **Native CUDA GPU backend** (`cuda/vanity_cuda.cu`, Blackwell `sm_120`):
  - Per-thread Montgomery batch inversion (`BATCH_K = 8`, 1 inversion per 8 keys)
  - Fast 25-byte Base58Check numeric range pre-filter for `--prefix` (skips `DoubleSHA` and Base58 encoding on >99.9% of candidates)
  - Full GPU Base58Check matching for `--suffix` and `--contains`
  - Automatic startup self-test verifying `GPU == CPU` bit-for-bit (`pubkey`, `addr_hash`, and Base58Check address)
  - Every candidate hit returned by the GPU is re-verified on the CPU before output or export
  - Statically linked CUDA runtime (`cudart_static`) — no extra CUDA DLLs required
- **Fast multithreaded CPU backend** (zero heap allocations in the hot loop, stack-allocated Base58Check)
- **Networks**: `--network main` (default, version `70`, `V...`), `test`, or `regtest` (version `127`, `t...`)
- **Validation**: rejects invalid Base58 characters (`0`, `O`, `I`, `l`) and mathematically unreachable 2nd characters upfront:
  - Mainnet (`70`): `VAfDvbsAhdSLFLm4iNKJwn454K32mPqK99` .. `VZzpuiATQouD4mu9jnedRuKrgpHyUdR9TU` (2nd char must be `A`–`Z`, excluding `I`/`O`)
  - Testnet/regtest (`127`): `t6vc3nrbAurGs3i17HJUavZuw4ioHk5oAo` .. `tWGD2u9st6K9gUr68hdo53qhZZyjzyfdV8`
- **Wallet export**: `--save-wallet <path>` writes an unencrypted `wallet.dat` JSON compatible with `vyriond` (auto-derives the quantum-ready SLH-DSA twin on first load)
- **Address checker**: `--check <addr>` validates Base58Check checksum and network version

## Performance (RTX 5070 Ti, `sm_120`)

Measured on an RTX 5070 Ti (shared load) vs 24 CPU threads:

| Backend | Pattern | Mode | Throughput |
|---|---|---|---:|
| CPU (24 threads) | `--prefix AIx -i` | Full | ~222K keys/s |
| RTX 5070 Ti (`--gpu`) | `--prefix Vexo -i` | Fast range (2 ranges) | **36.3M keys/s** |
| RTX 5070 Ti (`--gpu`) | `--prefix VVyRn` | Fast range (1 range) | **31.3M keys/s** |
| RTX 5070 Ti (`--gpu`) | `--suffix 999` | Full Base58 on GPU | **21.7M keys/s** |

## Usage

```powershell
# GPU search (prefix, case-insensitive)
.\vyrion-vanity.exe --gpu --prefix Vexo -i

# GPU search (exact case) and save a ready-to-use wallet.dat
.\vyrion-vanity.exe --gpu --prefix VExo --save-wallet wallet.dat

# GPU suffix / substring search
.\vyrion-vanity.exe --gpu --suffix 999
.\vyrion-vanity.exe --gpu --contains AI

# CPU-only search
.\vyrion-vanity.exe --prefix WoLf -t 8

# Testnet search
.\vyrion-vanity.exe --gpu --network test --prefix Lab --save-wallet wallet.dat

# Validate an address
.\vyrion-vanity.exe --check VXuG3Km3Y4PAx5FYHUUxY2QyTS8jwpQa75
```

### All Options

```
-p, --prefix <STR>         Desired prefix (with or without leading V/t)
-s, --suffix <STR>         Desired suffix
-c, --contains <STR>       Substring required anywhere in the address
-i, --ignore-case          Case-insensitive matching
-n, --network <NET>        Network: main (default, V...), test, or regtest (t...)
    --gpu                  Run on NVIDIA CUDA GPU
    --device <N>           CUDA device index (default: 0)
    --grid <N>             CUDA grid block count (default: SMs * 8)
    --block <N>            CUDA threads per block (default: 256)
    --batch <N>            Keys per GPU launch (default: auto)
-t, --threads <N>          Number of CPU worker threads (default: all cores)
    --count <N>            Stop after finding N matches (default: 1)
    --save-wallet <PATH>   Save matched seed as a Vyrion wallet.dat JSON file
    --force                Allow overwriting an existing file with --save-wallet
-o, --out <PATH>           Append matched addresses and seeds to a text file
    --check <ADDR>         Validate a Vyrion address checksum & network
-q, --quiet                Suppress periodic progress updates
-h, --help                 Show help
```

> **Security**: Run offline when generating high-value keys. Encrypt `wallet.dat` immediately after importing it into your Vyrion data folder.

## Building from Source

### CPU only (any platform with Rust)

```bash
cargo build --release
cargo test
```

### With NVIDIA CUDA GPU support (Windows)

Requires Rust, MSVC Build Tools / Visual Studio, and the CUDA Toolkit (default build targets `sm_120` — adjust `-arch=` for older GPUs, e.g. `sm_89` for RTX 40-series, `sm_86` for RTX 30-series):

```powershell
# 1. Compile the CUDA static library (from a Developer PowerShell with nvcc in PATH)
nvcc -use-local-env -O3 -arch=sm_120 -lib cuda\vanity_cuda.cu -o cuda\vyrion_vanity_cuda.lib

# 2. Build and test with the cuda feature
cargo test --features cuda
cargo build --release --features cuda
```

The resulting binary is `target\release\vyrion-vanity.exe`.

## License

MIT — see [LICENSE](LICENSE).

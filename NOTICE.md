# Third-party attribution

[Private source policy](LICENSE) · [Product terms](PRODUCT-LICENSE.md) · [Historical Apache terms](licenses/Apache-2.0.txt)

The native scorer implements the Boltz-2 fixed-pose inference architecture. The retained development weight bundles derive from the Boltz-2 affinity checkpoint. Boltz publishes its code and weights under the MIT license. [Boltz 2.2.1](https://github.com/jwohlwend/boltz/tree/v2.2.1) · [MIT license text](licenses/Boltz-MIT.txt)

The embedded canonical amino-acid and receptor-component tables use the Boltz-2 template format (MIT) and derive from wwPDB Chemical Component Dictionary definitions (CC0 1.0). [wwPDB Chemical Component Dictionary](https://www.wwpdb.org/data/ccd) · [wwPDB data usage policy](https://www.wwpdb.org/about/usage-policies)

The SP_Bench reference backend uses Boltzina at the revision in the provenance manifest. It is maintained in the original Apex reference edition and has its own MIT license. [Boltzina license at the pinned revision](https://github.com/ohuelab/boltzina/blob/227f2e534a23c8bdecf50f5f37af6d81069e84ec/LICENSE)

Direct Cargo dependencies are flate2, Serde and serde_json under MIT or Apache-2.0, and libloading under ISC. Resolved versions are pinned in the Cargo lockfile. NVIDIA driver and cuBLAS libraries must be provided by the host.

import streamlit as st
def create_citation_info():
        st.markdown("""
        <style>
        .model-section {
            background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
            border-left: 5px solid #667eea;
            padding: 20px;
            margin-bottom: 20px;
            border-radius: 10px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        }
        .model-title {
            font-size: 20px;
            font-weight: bold;
            color: #2c3e50;
            margin-bottom: 12px;
            display: flex;
            align-items: center;
            gap: 10px;
        }
        .model-icon {
            font-size: 24px;
        }
        .link-container {
            display: flex;
            gap: 12px;
            flex-wrap: wrap;
            margin-top: 10px;
        }
        .citation-link {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white !important;
            padding: 10px 20px;
            text-decoration: none;
            border-radius: 8px;
            font-size: 14px;
            font-weight: 500;
            display: inline-flex;
            align-items: center;
            gap: 8px;
            transition: all 0.3s ease;
            box-shadow: 0 2px 5px rgba(0,0,0,0.2);
        }
        .citation-link:hover {
            transform: translateY(-2px);
            box-shadow: 0 4px 12px rgba(102, 126, 234, 0.4);
        }
        .github-link {
            background: linear-gradient(135deg, #24292e 0%, #000000 100%);
            color: white !important;
            padding: 10px 20px;
            text-decoration: none;
            border-radius: 8px;
            font-size: 14px;
            font-weight: 500;
            display: inline-flex;
            align-items: center;
            gap: 8px;
            transition: all 0.3s ease;
            box-shadow: 0 2px 5px rgba(0,0,0,0.2);
        }
        .github-link:hover {
            transform: translateY(-2px);
            box-shadow: 0 4px 12px rgba(0,0,0,0.4);
        }
        .paper-icon::before {
            content: "📄";
            font-size: 16px;
        }
        .github-icon::before {
            content: "⚙️";
            font-size: 16px;
        }
        </style>

        <div class="model-section" style="border-left-color: #FF6F00;">
            <div class="model-title">
                <span class="model-icon">1️⃣</span>
                <span>uMLIP – Interactive Interface</span>
            </div>
            <div class="link-container">
                <a href="https://www.sciencedirect.com/science/article/pii/S2238785426004540?via%3Dihub" target="_blank" class="citation-link">
                    <span class="paper-icon"></span> Journal of Materials Research and Technology, 2026
                </a>
                <a href="https://github.com/bracerino/uMLIP-Interactive" target="_blank" class="github-link">
                    <span class="github-icon"></span> GitHub
                </a>
            </div>
        </div>

        <div class="model-section" style="border-left-color: #4CAF50;">
            <div class="model-title">
                <span class="model-icon">2️⃣</span>
                <span>MACE-MP</span>
            </div>
            <div class="link-container">
                <a href="https://arxiv.org/abs/2206.07697" target="_blank" class="citation-link">
                    <span class="paper-icon"></span> NeurIPS 2022 (MACE)
                </a>
                <a href="https://arxiv.org/abs/2401.00096" target="_blank" class="citation-link">
                    <span class="paper-icon"></span> arXiv Paper, 2025
                </a>
                <a href="https://github.com/ACEsuit/mace-foundations" target="_blank" class="github-link">
                    <span class="github-icon"></span> GitHub
                </a>
            </div>
        </div>

        <div class="model-section" style="border-left-color: #FF9800;">
            <div class="model-title">
                <span class="model-icon">3️⃣</span>
                <span>MACE-OFF (Organic)</span>
            </div>
            <div class="link-container">
                <a href="https://arxiv.org/abs/2206.07697" target="_blank" class="citation-link">
                    <span class="paper-icon"></span> NeurIPS 2022 (MACE)
                </a>
                <a href="https://pubs.acs.org/doi/abs/10.1021/jacs.4c07099" target="_blank" class="citation-link">
                    <span class="paper-icon"></span> JACS MACE-OFF Paper, 2025
                </a>
                <a href="https://github.com/ACEsuit/mace-off" target="_blank" class="github-link">
                    <span class="github-icon"></span> GitHub
                </a>
            </div>
        </div>

        <div class="model-section" style="border-left-color: #9C27B0;">
            <div class="model-title">
                <span class="model-icon">4️⃣</span>
                <span>MACE-MH (Multi-Head Foundation)</span>
            </div>
            <div class="link-container">
                <a href="https://arxiv.org/abs/2206.07697" target="_blank" class="citation-link">
                    <span class="paper-icon"></span> NeurIPS 2022 (MACE)
                </a>
                <a href="https://arxiv.org/abs/2510.25380" target="_blank" class="citation-link">
                    <span class="paper-icon"></span> arXiv Paper, 2025
                </a>
                <a href="https://github.com/ACEsuit/mace-foundations" target="_blank" class="github-link">
                    <span class="github-icon"></span> GitHub
                </a>
            </div>
        </div>

        <div class="model-section" style="border-left-color: #2196F3;">
            <div class="model-title">
                <span class="model-icon">5️⃣</span>
                <span>CHGNet</span>
            </div>
            <div class="link-container">
                <a href="https://www.nature.com/articles/s42256-023-00716-3" target="_blank" class="citation-link">
                    <span class="paper-icon"></span> Nature Machine Intelligence, 2023
                </a>
                <a href="https://github.com/CederGroupHub/chgnet" target="_blank" class="github-link">
                    <span class="github-icon"></span> GitHub
                </a>
            </div>
        </div>

        <div class="model-section" style="border-left-color: #FF5722;">
            <div class="model-title">
                <span class="model-icon">6️⃣</span>
                <span>SevenNet</span>
            </div>
            <div class="link-container">
                <a href="https://pubs.acs.org/doi/full/10.1021/jacs.4c14455?casa_token=4BHW_eAM-5gAAAAA%3AgvZXUbXDbgWtlsARu2CMr6cOwu_2dGrN2gLhf3jxFEWSDMXuyu4FZwCxoKaJHJYxEhz_clsSQ-jPfwVRig8" target="_blank" class="citation-link">
                    <span class="paper-icon"></span> JACS Paper, 2024
                </a>
                <a href="https://doi.org/10.1021/acs.jcim.6c01103" target="_blank" class="citation-link">
                    <span class="paper-icon"></span> J. Chem. Inf. Model., 2026 (SevenNet-Nano)
                </a>
                <a href="https://github.com/MDIL-SNU/SevenNet" target="_blank" class="github-link">
                    <span class="github-icon"></span> GitHub
                </a>
            </div>
        </div>

        <div class="model-section" style="border-left-color: #00BCD4;">
            <div class="model-title">
                <span class="model-icon">7️⃣</span>
                <span>MatterSim</span>
            </div>
            <div class="link-container">
                <a href="https://arxiv.org/abs/2405.04967" target="_blank" class="citation-link">
                    <span class="paper-icon"></span> arXiv Paper, 2024
                </a>
                <a href="https://github.com/microsoft/mattersim" target="_blank" class="github-link">
                    <span class="github-icon"></span> GitHub
                </a>
            </div>
        </div>

        <div class="model-section" style="border-left-color: #E91E63;">
            <div class="model-title">
                <span class="model-icon">8️⃣</span>
                <span>ORB-v3 Models</span>
            </div>
            <div class="link-container">
                <a href="https://arxiv.org/abs/2504.06231" target="_blank" class="citation-link">
                    <span class="paper-icon"></span> arXiv Paper, 2025
                </a>
                <a href="https://github.com/orbital-materials/orb-models" target="_blank" class="github-link">
                    <span class="github-icon"></span> GitHub
                </a>
            </div>
        </div>

        <div class="model-section" style="border-left-color: #795548;">
            <div class="model-title">
                <span class="model-icon">9️⃣</span>
                <span>Nequix</span>
            </div>
            <div class="link-container">
                <a href="https://arxiv.org/abs/2508.16067" target="_blank" class="citation-link">
                    <span class="paper-icon"></span> arXiv Paper, 2025
                </a>
                <a href="https://github.com/atomicarchitects/nequix" target="_blank" class="github-link">
                    <span class="github-icon"></span> GitHub
                </a>
            </div>
        </div>

        <div class="model-section" style="border-left-color: #009688;">
            <div class="model-title">
                <span class="model-icon">⚛️</span>
                <span>Allegro / NequIP</span>
            </div>
            <div class="link-container">
                <a href="https://arxiv.org/abs/2204.05249" target="_blank" class="citation-link">
                    <span class="paper-icon"></span> Allegro: arXiv Paper, Nat. Commun. 14 (2023)
                </a>
                <a href="https://github.com/mir-group/allegro" target="_blank" class="github-link">
                    <span class="github-icon"></span> GitHub (allegro)
                </a>
                <a href="https://github.com/mir-group/nequip" target="_blank" class="github-link">
                    <span class="github-icon"></span> GitHub (nequip)
                </a>
                <a href="https://www.nequip.net/models" target="_blank" class="github-link">
                    <span class="github-icon"></span> Model registry (nequip.net)
                </a>
            </div>
        </div>

        <div class="model-section" style="border-left-color: #E91E63;">
            <div class="model-title">
                <span class="model-icon">🔟</span>
                <span>UPET</span>
            </div>
            <div class="link-container">
                <a href="https://www.nature.com/articles/s41467-025-65662-7" target="_blank" class="citation-link">
                    <span class="paper-icon"></span> Nature Communications, 2025 (PET-MAD)
                </a>
                <a href="https://arxiv.org/abs/2603.02089" target="_blank" class="citation-link">
                    <span class="paper-icon"></span> arXiv Paper, 2026 (UPET)
                </a>
                <a href="https://github.com/lab-cosmo/upet" target="_blank" class="github-link">
                    <span class="github-icon"></span> GitHub
                </a>
            </div>
        </div>

        <div class="model-section" style="border-left-color: #26A69A;">
            <div class="model-title">
                <span class="model-icon">1️⃣1️⃣</span>
                <span>GRACE (Graph Atomic Cluster Expansion)</span>
            </div>
            <div class="link-container">
                <a href="https://www.nature.com/articles/s41524-026-01979-1" target="_blank" class="citation-link">
                    <span class="paper-icon"></span> npj Computational Materials, 2026
                </a>
                <a href="https://github.com/ICAMS/grace-tensorpotential" target="_blank" class="github-link">
                    <span class="github-icon"></span> GitHub
                </a>
            </div>
        </div>

        <div class="model-section" style="border-left-color: #0866FF;">
            <div class="model-title">
                <span class="model-icon">1️⃣2️⃣</span>
                <span>UMA (Universal Model for Atoms, Meta FAIR Chemistry)</span>
            </div>
            <div class="link-container">
                <a href="https://arxiv.org/abs/2506.23971" target="_blank" class="citation-link">
                    <span class="paper-icon"></span> arXiv:2506.23971, 2025
                </a>
                <a href="https://github.com/facebookresearch/fairchem" target="_blank" class="github-link">
                    <span class="github-icon"></span> GitHub
                </a>
                <a href="https://huggingface.co/facebook/UMA" target="_blank" class="github-link">
                    <span class="github-icon"></span> Weights (gated)
                </a>
            </div>
        </div>

        <div class="model-section" style="border-left-color: #E8710A;">
            <div class="model-title">
                <span class="model-icon">1️⃣3️⃣</span>
                <span>DPA (DeePMD-kit large atomic models)</span>
            </div>
            <p style="margin:4px 0 10px 0; color:#2c3e50; font-size:14px;">
                Cite the paper for the generation you actually used, plus DeePMD-kit
                itself. DPA4 and DPA4C are <b>separate papers</b>, and the dataset
                behind the checkpoint (OMat24 or OMol25) is acknowledged separately.
            </p>
            <div class="link-container">
                <a href="https://arxiv.org/abs/2312.15492" target="_blank" class="citation-link">
                    <span class="paper-icon"></span> DPA-2 &mdash; npj Comput. Mater. 10, 293 (2024)
                </a>
                <a href="https://arxiv.org/abs/2506.01686" target="_blank" class="citation-link">
                    <span class="paper-icon"></span> DPA-3 &mdash; arXiv:2506.01686 (2025)
                </a>
                <a href="https://arxiv.org/abs/2606.02419" target="_blank" class="citation-link">
                    <span class="paper-icon"></span> DPA4 &mdash; arXiv:2606.02419 (2026)
                </a>
                <a href="https://arxiv.org/abs/2608.19041" target="_blank" class="citation-link">
                    <span class="paper-icon"></span> DPA4C &mdash; arXiv:2608.19041 (2026)
                </a>
            </div>
            <div class="link-container">
                <a href="https://arxiv.org/abs/2502.19161" target="_blank" class="citation-link">
                    <span class="paper-icon"></span> DeePMD-kit v3 &mdash; JCTC (2025)
                </a>
                <a href="https://doi.org/10.1016/j.cpc.2018.03.016" target="_blank" class="citation-link">
                    <span class="paper-icon"></span> DeePMD-kit &mdash; Comput. Phys. Commun. 228, 178 (2018)
                </a>
                <a href="https://github.com/deepmodeling/deepmd-kit" target="_blank" class="github-link">
                    <span class="github-icon"></span> GitHub
                </a>
                <a href="https://huggingface.co/deepmodelingcommunity" target="_blank" class="github-link">
                    <span class="github-icon"></span> Weights
                </a>
            </div>
            <p style="margin:10px 0 0 0; color:#2c3e50; font-size:13px;">
                Datasets: OMat24 &mdash;
                <a href="https://arxiv.org/abs/2410.12771" target="_blank">Barroso-Luque et al., Nat. Comput. Sci. 6, 642 (2026)</a>;
                OMol25 &mdash;
                <a href="https://arxiv.org/abs/2505.08762" target="_blank">Levine et al., arXiv:2505.08762 (2025)</a>.
                DPA4 / DPA4C weights are CC-BY-NC-4.0 (non-commercial); DPA-2 / DPA-3 are CC-BY-4.0.
            </p>
        </div>

        <div class="model-section" style="border-left-color: #1A73E8;">
            <div class="model-title">
                <span class="model-icon">1️⃣4️⃣</span>
                <span>ALIGNN-FF</span>
            </div>
            <p style="margin:4px 0 10px 0; color:#2c3e50; font-size:14px;">
                Cite the ALIGNN architecture and the ALIGNN-FF force field. The
                MATPES checkpoints are ALIGNN 2.0 models, so add that paper and the
                dataset behind them.
            </p>
            <div class="link-container">
                <a href="https://doi.org/10.1038/s41524-021-00650-1" target="_blank" class="citation-link">
                    <span class="paper-icon"></span> ALIGNN &mdash; npj Comput. Mater. 7, 185 (2021)
                </a>
                <a href="https://doi.org/10.1039/D2DD00096B" target="_blank" class="citation-link">
                    <span class="paper-icon"></span> ALIGNN-FF &mdash; Digital Discovery 2, 346 (2023)
                </a>
                <a href="https://arxiv.org/abs/2609.19487" target="_blank" class="citation-link">
                    <span class="paper-icon"></span> ALIGNN 2.0 &mdash; arXiv:2609.19487 (2026)
                </a>
                <a href="https://github.com/atomgptlab/alignn" target="_blank" class="github-link">
                    <span class="github-icon"></span> GitHub
                </a>
                <a href="https://figshare.com/projects/ALIGNN_models/126478" target="_blank" class="github-link">
                    <span class="github-icon"></span> Weights
                </a>
            </div>
            <p style="margin:10px 0 0 0; color:#2c3e50; font-size:13px;">
                Dataset: MatPES &mdash;
                <a href="https://arxiv.org/abs/2503.04070" target="_blank">Kaplan et al., arXiv:2503.04070 (2025)</a>.
            </p>
        </div>

        <div class="model-section" style="border-left-color: #7B1FA2;">
            <div class="model-title">
                <span class="model-icon">1️⃣5️⃣</span>
                <span>Prophet (Kairos Materials)</span>
            </div>
            <p style="margin:4px 0 10px 0; color:#2c3e50; font-size:14px;">
                Research-preview models. Cite the technical report, and the datasets
                the models are pretrained on.
            </p>
            <div class="link-container">
                <a href="https://www.kairosmaterials.com/papers/Prophet.pdf" target="_blank" class="citation-link">
                    <span class="paper-icon"></span> Prophet &mdash; technical report (2026)
                </a>
                <a href="https://github.com/kairosmaterial/prophet" target="_blank" class="github-link">
                    <span class="github-icon"></span> GitHub
                </a>
                <a href="https://huggingface.co/kairosmaterial/prophet" target="_blank" class="github-link">
                    <span class="github-icon"></span> Weights
                </a>
            </div>
            <p style="margin:10px 0 0 0; color:#2c3e50; font-size:13px;">
                Datasets: OMat24 &mdash;
                <a href="https://arxiv.org/abs/2410.12771" target="_blank">Barroso-Luque et al., Nat. Comput. Sci. 6, 642 (2026)</a>;
                ELEMENTA &mdash;
                <a href="https://huggingface.co/datasets/kairosmaterial/ELEMENTA" target="_blank">Kairos Materials</a>.
                Code MIT, weights CC-BY-4.0.
            </p>
        </div>

        <div class="model-section" style="border-left-color: #00897B;">
            <div class="model-title">
                <span class="model-icon">1️⃣6️⃣</span>
                <span>uMOF (MACE fine-tuned for MOFs)</span>
            </div>
            <p style="margin:4px 0 10px 0; color:#2c3e50; font-size:14px;">
                uMOF-MH and uMOF-POLAR, fine-tuned from MACE-MH-1 and MACE-POLAR-1-M on
                r2SCAN-D4 data for 19,950 metal-organic frameworks. Cite the uMOF paper
                and the MACE foundation model it starts from.
            </p>
            <div class="link-container">
                <a href="https://arxiv.org/abs/2608.28100" target="_blank" class="citation-link">
                    <span class="paper-icon"></span> Inizan et al., arXiv:2608.28100 (2026)
                </a>
                <a href="https://doi.org/10.6084/m9.figshare.33311829" target="_blank" class="github-link">
                    <span class="github-icon"></span> Weights &amp; data (Figshare)
                </a>
            </div>
            <p style="margin:10px 0 0 0; color:#2c3e50; font-size:13px;">
                Weights and data CC BY 4.0.
            </p>
        </div>

        <div class="model-section" style="border-left-color: #0052D9;">
            <div class="model-title">
                <span class="model-icon">1️⃣7️⃣</span>
                <span>HyFF (Tencent Hunyuan)</span>
            </div>
            <p style="margin:4px 0 10px 0; color:#2c3e50; font-size:14px;">
                Force fields for inorganic materials and molecules. Cite the technical
                report, and the datasets the chosen model is trained on.
            </p>
            <div class="link-container">
                <a href="https://github.com/Tencent-Hunyuan/Hyra-results/blob/main/AI4Science/hyff/paper/HyFF_Technical_Report.pdf" target="_blank" class="citation-link">
                    <span class="paper-icon"></span> Hyra Team, HyFF: Atomic Foundation Models on the Speed&ndash;Accuracy Frontier, technical report (2026)
                </a>
                <a href="https://github.com/Tencent-Hunyuan/Hyra-results/tree/main/AI4Science/hyff" target="_blank" class="github-link">
                    <span class="github-icon"></span> GitHub
                </a>
            </div>
            <p style="margin:10px 0 0 0; color:#2c3e50; font-size:13px;">
                Datasets: materials models &mdash; OMat24, MPtrj, sAlex, MDR Phonon PBE;
                molecular models &mdash; OMol25. Code and weights Apache-2.0.
            </p>
        </div>

        <div class="model-section" style="border-left-color: #2E8B57;">
            <div class="model-title">
                <span class="model-icon">1️⃣8️⃣</span>
                <span>NEP (neuroevolution potential) &mdash; run in GPUMD</span>
            </div>
            <p style="margin:4px 0 10px 0; color:#2c3e50; font-size:14px;">
                NEP models are evaluated by GPUMD. Cite GPUMD, and the paper of the NEP
                model you use (NEP89, UNEP-v1, carbon / silicon models: see the GPUMD
                potentials list).
            </p>
            <div class="link-container">
                <a href="https://doi.org/10.1063/5.0106617" target="_blank" class="citation-link">
                    <span class="paper-icon"></span> Fan et al., GPUMD: A package for constructing accurate machine-learned potentials and performing highly efficient atomistic simulations, J. Chem. Phys. 157, 114801 (2022)
                </a>
                <a href="https://doi.org/10.1038/s43588-026-01009-6" target="_blank" class="citation-link">
                    <span class="paper-icon"></span> Liang et al., NEP89: universal neuroevolution potential for inorganic and organic materials across 89 elements, Nat. Comput. Sci. (2026)
                </a>
                <a href="https://github.com/brucefan1983/GPUMD/tree/master/potentials/nep" target="_blank" class="github-link">
                    <span class="github-icon"></span> GPUMD &amp; NEP models
                </a>
            </div>
        </div>

        <div class="model-section" style="border-left-color: #E65100;">
            <div class="model-title">
                <span class="model-icon">1️⃣9️⃣</span>
                <span>TurboMACE engine (when ticked for a MACE model)</span>
            </div>
            <p style="margin:4px 0 10px 0; color:#2c3e50; font-size:14px;">
                Fast C++/CUDA evaluation of MACE models. Cite the TurboMACE paper in
                addition to the MACE model you run.
            </p>
            <div class="link-container">
                <a href="https://arxiv.org/abs/2612.15932" target="_blank" class="citation-link">
                    <span class="paper-icon"></span> Soulas, Slocombe, Smith &amp; Scanlon, TurboMACE, arXiv:2612.15932 (2026)
                </a>
                <a href="https://github.com/SMTG-Bham/TurboMACE" target="_blank" class="github-link">
                    <span class="github-icon"></span> GitHub
                </a>
            </div>
        </div>
        """, unsafe_allow_html=True)

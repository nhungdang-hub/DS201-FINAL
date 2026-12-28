# I42D - Low-alpha CAD
One new inference arm (alpha=0.10), 300 disjoint validation IDs, original I29 checkpoint.
Upload this ZIP to MyDrive/DS201_I42D and run the supplied notebook on T4 with Internet.
Existing pilot and two visualization cases excluded. Baseline from I32 beam 3.
No test set, no human factuality data, no adaptive policy, no training.
GPU preflight must PASS before inference; resume requires the same runtime/config.
BERTScore computes both arms together; automatic gate requires ROUGE-L delta >=0.2, lower CI >0, and BERTScore delta >=0. No factuality conclusion.

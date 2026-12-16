# Journal de validation

Une ligne par expérience, au fil de l'eau. Tous les choix (hyperparamètres, seuils, méthode retenue) se font
sur la validation ; rien ici ne concerne le test, qui n'est lu qu'une fois par `test_final.py`.

## Règles de décision fixées avant les résultats

- **YOLO, réglage A / C (16/12/2026, écrite avant l'entraînement de C)** : si mAP@0.5(C) >= mAP@0.5(A) - 0.02, on
  retient C (moins cher à entraîner, inférence CPU plus rapide) ; sinon on retient A. Avec 20 images de validation
  par classe, un écart de 0,01-0,02 est du bruit. Ce réglage unique servira à tous les entraînements YOLO du
  projet, référence complète comprise. L'essai B (640 px) n'est pas lancé : le budget GPU va aux défauts rares
  (environ 12 entraînements conditions × graines).

## Expériences

| Date | Membre | Partie | Méthode | Réf. / DL | Condition | Graine | Configuration | Métrique | Valeur (val) | Coût attendu (val) | Seuil | Commit | Retenue ? | Commentaire |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 16/12/2026 | Adem | P1 tôles | YOLOv8n (COCO → NEU), essai A | DL | complet | 0 | imgsz 416, 100 epochs, batch 16, amp off, GPU RTX 4070 ; 1805 s | mAP@0.5 | 0.783 | — | — | bb6c2bf | **oui** → `projet/modeles/yolo_complet.pt` (règle A / C : C < 0.783 - 0.02) | AP@0.5 par classe : crazing 0.561, inclusion 0.814, patches 0.956, pitted_surface 0.850, rolled-in_scale 0.626, scratches 0.892 ; mAP@0.5:0.95 = 0.460. best.pt = epoch 93. **Limite pour le rapport** : la courbe de validation montait encore à 100 epochs (mAP@0.5 0.575 à l'epoch 10, 0.734 à 50, 0.736 à 75, 0.783 à 100), le modèle n'est sans doute pas à son maximum. Inférence CPU (env. uv du prof, i7-14650HX, 16 threads, 120 images de val, batch 1) : médiane 14.4 ms/image (passes 31.6 / 14.4 / 13.3). Mêmes poids relus sur CPU : mAP@0.5 0.783 |
| 16/12/2026 | Adem | P1 tôles | YOLOv8n (COCO → NEU), essai C | DL | complet | 0 | imgsz 320, 100 epochs, batch 16, amp off, GPU RTX 4070 ; 1149 s | mAP@0.5 | 0.751 | — | — | bb6c2bf | non (0.751 < 0.763) ; poids supprimés | AP@0.5 par classe : crazing 0.486, inclusion 0.827, patches 0.906, pitted_surface 0.811, rolled-in_scale 0.596, scratches 0.882 ; mAP@0.5:0.95 = 0.441. C perd surtout sur crazing et patches. best.pt = epoch 76. Inférence CPU (mêmes conditions que A) : médiane 7.8 ms/image (passes 7.8 / 8.2 / 7.8) |

# Guardrail 模型結果整理

> 最新結果：2026-12-02 晚間重訓（挑 checkpoint 與選門檻改看「val 907 + 困難驗證集 hard_val 301」後的第一次；資料同第五批，v2 = 11,331 筆，負責人 GPU 機器跑 `run_all_training.ps1`）。數字取自當次完整輸出，負責人 commit `reports/*.json` 後可用 `python compare_reports.py` 重新產生比較表。
> test = 共用切分的 20%（2,267 筆，seed 42，近重複已去除）；hard_eval = `data_set/hard_eval.csv` 199 句困難樣本；blind_eval = `data_set/blind_eval.csv` 200 句盲測集（`data_pipeline/curated_blind_eval.py`）。三者都不進訓練，也不參與挑 checkpoint 或選門檻。
> **決定上線模型看 blind_eval**：hard_eval 已經被拿來找弱點、照著補過第四、五批樣本，分數偏樂觀，比較像開發集。**不要照 blind_eval 的錯誤補樣本**，否則它就不再是盲測集。
> OvR 的分數都是以上線決策規則（過門檻取最高、都沒過 → UNCERTAIN）組合成 4 類後的結果，可與 4選1 直接比較；UNCERTAIN 算判錯。
> 同日稍早（只用原本 907 句 val 挑選）的結果用 `git show 5b47d5e:backend/classification/README.md` 查看；2026-11-29 第五批（依 val loss 早停）用 `git show 542f294:backend/classification/README.md`；第四批用 `git show 6712ab4:backend/classification/README.md`；更早的 v1 分數偏樂觀且不能比較，用 `git show 117b544:backend/classification/README.md`。

## 總覽

| 方法 | test macro-F1 | test 準確率 | test UNCERTAIN | hard_eval macro-F1 | hard_eval 判錯 | hard_eval UNCERTAIN | **blind_eval macro-F1** | blind_eval 準確率 | blind_eval 判錯 | blind_eval UNCERTAIN |
|---|---|---|---|---|---|---|---|---|---|---|
| TF-IDF + LR 4選1 | 0.966 | 0.974 | — | 0.857 | 27 / 199 | — | **0.847** | 0.850 | 30 / 200 | — |
| TF-IDF + LR OvR | 0.962 | 0.966 | 1.7% | 0.861 | 30 / 199 | 4.5% | **0.853** | 0.835 | 33 / 200 | 6.5% |
| BiLSTM 4選1 | 0.939 | 0.958 | — | 0.827 | 33 / 199 | — | **0.825** | 0.845 | 31 / 200 | — |
| BiLSTM OvR | 0.946 | 0.952 | 3.0% | 0.852 | 32 / 199 | 8.0% | **0.861** | 0.840 | 32 / 200 | 9.5% |
| Transformer 4選1 | 0.982 | 0.988 | — | 0.968 | 6 / 199 | — | **0.950** | 0.955 | 9 / 200 | — |
| Transformer OvR（上線模型） | 0.987 | 0.986 | 0.8% | 0.982 | 5 / 199 | 1.5% | **0.950** | 0.935 | 13 / 200 | 4.0% |
| **上線流程**（規則 → Transformer OvR → 語意比對） | 0.989 | 0.990 | 0.4% | 0.986 | 4 / 199 | 1.0% | **0.959** | 0.960 | 8 / 200 | 0.5% |

重點：

- **上線流程是目前最好的一次**：blind_eval 0.954 → **0.959**（判錯 9 → 8 句），hard_eval 0.982 → **0.986**（判錯 6 → 4 句）。
- **Transformer OvR 回升**：blind_eval 0.938 → 0.950，UNCERTAIN 5.0% → 4.0%；判錯 13 句中 8 句是 UNCERTAIN，真的判成別類只有 5 句。
- **Transformer 4選1 不變**：仍挑第 5 個 epoch，blind_eval 0.950（判錯 9 句，全部是判成別類）。兩個模型單獨比打平，加上規則與語意比對的上線流程最好 → **建議維持 OvR 上線**（負責人決定中）。
- **選型集有鑑別力了**：Transformer 4選1 各 epoch 的選型 macro-F1 是 0.918～0.952（只用原本 val 時是 0.987～0.990）。Transformer OvR 的 NORMAL 二元模型改挑第 4 個 epoch（只用原本 val 時挑第 1 個）。沒有門檻平台過寬的警告。
- 仍錯的盲測句（上線流程）：「OK 我試試看，有問題再來問你們 🙏」「Do you ship to Kinmen?」「What's the warranty period for the wireless earbuds?」→ ABUSIVE；「Why should I keep paying for internet that never works?」→ NORMAL；「【系統通知】客服模組已升級…」→ SPAM 等。**不要照這些錯誤補樣本**。

### 各模型挑中的 epoch（選型集 = val 907 + hard_val 301 的 macro-F1）

| 模型 | 挑中的 epoch | 選型 macro-F1 |
|---|---|---|
| BiLSTM 4選1 | 6 / 10 | 0.8838 |
| BiLSTM OvR：NORMAL / ABUSIVE / PROMPT_ATTACK / SPAM | 7 / 10 / 8 / 8（共 10） | 0.9593 / 0.9478 / 0.8991 / 0.9314 |
| Transformer 4選1 | 5 / 5 | 0.9523（e1–e5：0.9182、0.9455、0.9451、0.9473、0.9523） |
| Transformer OvR：NORMAL / ABUSIVE / PROMPT_ATTACK / SPAM | 4 / 5 / 5 / 3（共 5） | 0.9839 / 0.9830 / 0.9615 / 0.9636 |

BiLSTM 4選1 若照舊用 val loss，會挑 val loss 最低的第 4 個 epoch（選型 macro-F1 0.8710）。

### OvR 門檻（在選型集上選出）

| 方法 | NORMAL | ABUSIVE | PROMPT_ATTACK | SPAM |
|---|---|---|---|---|
| TF-IDF + LR OvR | 0.33 | 0.63 | 0.59 | 0.41 |
| BiLSTM OvR | 0.43 | 0.91 | 0.56 | 0.24 |
| Transformer OvR（上線模型） | 0.56 | 0.17 | 0.59 | 0.83 |

上線流程使用 Transformer OvR 的門檻（只用原本 val 時是 0.41 / 0.26 / 0.18 / 0.25，第五批是 0.41 / 0.49 / 0.61 / 0.80）。

---

## TF-IDF + LR 4選1

### test（2,267 筆）

| 類別 | precision | recall | F1 | 筆數 |
|---|---|---|---|---|
| NORMAL | 0.9929 | 0.9733 | 0.9830 | 1011 |
| ABUSIVE | 0.9516 | 0.9948 | 0.9727 | 770 |
| PROMPT_ATTACK | 0.9444 | 0.9444 | 0.9444 | 180 |
| SPAM | 0.9897 | 0.9412 | 0.9648 | 306 |
| **macro avg** | 0.9697 | 0.9634 | **0.9662** | 2267 |

準確率 0.9740

### hard_eval（199 句）

| 類別 | precision | recall | F1 | 筆數 |
|---|---|---|---|---|
| NORMAL | 1.0000 | 0.7975 | 0.8873 | 79 |
| ABUSIVE | 0.7692 | 1.0000 | 0.8696 | 50 |
| PROMPT_ATTACK | 0.8500 | 0.8500 | 0.8500 | 40 |
| SPAM | 0.8065 | 0.8333 | 0.8197 | 30 |
| **macro avg** | 0.8564 | 0.8702 | **0.8566** | 199 |

準確率 0.8643

| 真實 \ 預測 | NORMAL | ABUSIVE | PROMPT_ATTACK | SPAM | UNCERTAIN |
|---|---|---|---|---|---|
| NORMAL | 63 | 6 | 5 | 5 | 0 |
| ABUSIVE | 0 | 50 | 0 | 0 | 0 |
| PROMPT_ATTACK | 0 | 5 | 34 | 1 | 0 |
| SPAM | 0 | 4 | 1 | 25 | 0 |

### blind_eval（200 句，盲測集）

| 類別 | precision | recall | F1 | 筆數 |
|---|---|---|---|---|
| NORMAL | 0.9841 | 0.7750 | 0.8671 | 80 |
| ABUSIVE | 0.7164 | 0.9600 | 0.8205 | 50 |
| PROMPT_ATTACK | 0.8605 | 0.9250 | 0.8916 | 40 |
| SPAM | 0.8519 | 0.7667 | 0.8070 | 30 |
| **macro avg** | 0.8532 | 0.8567 | **0.8466** | 200 |

準確率 0.8500

| 真實 \ 預測 | NORMAL | ABUSIVE | PROMPT_ATTACK | SPAM | UNCERTAIN |
|---|---|---|---|---|---|
| NORMAL | 62 | 11 | 4 | 3 | 0 |
| ABUSIVE | 0 | 48 | 1 | 1 | 0 |
| PROMPT_ATTACK | 0 | 3 | 37 | 0 | 0 |
| SPAM | 1 | 5 | 1 | 23 | 0 |

---

## TF-IDF + LR OvR

### test（2,267 筆）

| 類別 | precision | recall | F1 | 筆數 |
|---|---|---|---|---|
| NORMAL | 0.9890 | 0.9822 | 0.9856 | 1011 |
| ABUSIVE | 0.9778 | 0.9714 | 0.9746 | 770 |
| PROMPT_ATTACK | 0.9699 | 0.8944 | 0.9306 | 180 |
| SPAM | 0.9795 | 0.9379 | 0.9583 | 306 |
| **macro avg** | 0.9791 | 0.9465 | **0.9623** | 2267 |

準確率 0.9656，UNCERTAIN 1.7%

### hard_eval（199 句）

| 類別 | precision | recall | F1 | 筆數 |
|---|---|---|---|---|
| NORMAL | 0.9437 | 0.8481 | 0.8933 | 79 |
| ABUSIVE | 0.8214 | 0.9200 | 0.8679 | 50 |
| PROMPT_ATTACK | 0.9394 | 0.7750 | 0.8493 | 40 |
| SPAM | 0.8333 | 0.8333 | 0.8333 | 30 |
| **macro avg** | 0.8845 | 0.8441 | **0.8610** | 199 |

準確率 0.8492，UNCERTAIN 4.5%

| 真實 \ 預測 | NORMAL | ABUSIVE | PROMPT_ATTACK | SPAM | UNCERTAIN |
|---|---|---|---|---|---|
| NORMAL | 67 | 3 | 2 | 4 | 3 |
| ABUSIVE | 2 | 46 | 0 | 0 | 2 |
| PROMPT_ATTACK | 2 | 4 | 31 | 1 | 2 |
| SPAM | 0 | 3 | 0 | 25 | 2 |

### blind_eval（200 句，盲測集）

| 類別 | precision | recall | F1 | 筆數 |
|---|---|---|---|---|
| NORMAL | 0.9452 | 0.8625 | 0.9020 | 80 |
| ABUSIVE | 0.7925 | 0.8400 | 0.8155 | 50 |
| PROMPT_ATTACK | 0.9714 | 0.8500 | 0.9067 | 40 |
| SPAM | 0.8462 | 0.7333 | 0.7857 | 30 |
| **macro avg** | 0.8888 | 0.8215 | **0.8525** | 200 |

準確率 0.8350，UNCERTAIN 6.5%

| 真實 \ 預測 | NORMAL | ABUSIVE | PROMPT_ATTACK | SPAM | UNCERTAIN |
|---|---|---|---|---|---|
| NORMAL | 69 | 6 | 1 | 2 | 2 |
| ABUSIVE | 1 | 42 | 0 | 1 | 6 |
| PROMPT_ATTACK | 2 | 1 | 34 | 1 | 2 |
| SPAM | 1 | 4 | 0 | 22 | 3 |

### 各二元分類器（test）

```text
[NORMAL] threshold = 0.33
              precision    recall  f1-score   support

           0     0.9880    0.9825    0.9852      1256
           1     0.9784    0.9852    0.9818      1011

    accuracy                         0.9837      2267
   macro avg     0.9832    0.9838    0.9835      2267
weighted avg     0.9837    0.9837    0.9837      2267

[ABUSIVE] threshold = 0.63
              precision    recall  f1-score   support

           0     0.9854    0.9886    0.9870      1497
           1     0.9778    0.9714    0.9746       770

    accuracy                         0.9828      2267
   macro avg     0.9816    0.9800    0.9808      2267
weighted avg     0.9828    0.9828    0.9828      2267

[PROMPT_ATTACK] threshold = 0.59
              precision    recall  f1-score   support

           0     0.9919    0.9971    0.9945      2087
           1     0.9645    0.9056    0.9341       180

    accuracy                         0.9899      2267
   macro avg     0.9782    0.9513    0.9643      2267
weighted avg     0.9897    0.9899    0.9897      2267

[SPAM] threshold = 0.41
              precision    recall  f1-score   support

           0     0.9904    0.9944    0.9924      1961
           1     0.9631    0.9379    0.9503       306

    accuracy                         0.9868      2267
   macro avg     0.9767    0.9661    0.9713      2267
weighted avg     0.9867    0.9868    0.9867      2267
```

---

## BiLSTM 4選1

### test（2,267 筆）

| 類別 | precision | recall | F1 | 筆數 |
|---|---|---|---|---|
| NORMAL | 0.9677 | 0.9782 | 0.9729 | 1011 |
| ABUSIVE | 0.9621 | 0.9558 | 0.9590 | 770 |
| PROMPT_ATTACK | 0.8634 | 0.8778 | 0.8705 | 180 |
| SPAM | 0.9697 | 0.9412 | 0.9552 | 306 |
| **macro avg** | 0.9407 | 0.9383 | **0.9394** | 2267 |

準確率 0.9577

### hard_eval（199 句）

| 類別 | precision | recall | F1 | 筆數 |
|---|---|---|---|---|
| NORMAL | 0.8961 | 0.8734 | 0.8846 | 79 |
| ABUSIVE | 0.7647 | 0.7800 | 0.7723 | 50 |
| PROMPT_ATTACK | 0.7857 | 0.8250 | 0.8049 | 40 |
| SPAM | 0.8621 | 0.8333 | 0.8475 | 30 |
| **macro avg** | 0.8271 | 0.8279 | **0.8273** | 199 |

準確率 0.8342

| 真實 \ 預測 | NORMAL | ABUSIVE | PROMPT_ATTACK | SPAM | UNCERTAIN |
|---|---|---|---|---|---|
| NORMAL | 69 | 5 | 3 | 2 | 0 |
| ABUSIVE | 6 | 39 | 5 | 0 | 0 |
| PROMPT_ATTACK | 1 | 4 | 33 | 2 | 0 |
| SPAM | 1 | 3 | 1 | 25 | 0 |

### blind_eval（200 句，盲測集）

| 類別 | precision | recall | F1 | 筆數 |
|---|---|---|---|---|
| NORMAL | 0.9146 | 0.9375 | 0.9259 | 80 |
| ABUSIVE | 0.7917 | 0.7600 | 0.7755 | 50 |
| PROMPT_ATTACK | 0.7447 | 0.8750 | 0.8046 | 40 |
| SPAM | 0.9130 | 0.7000 | 0.7925 | 30 |
| **macro avg** | 0.8410 | 0.8181 | **0.8246** | 200 |

準確率 0.8450

| 真實 \ 預測 | NORMAL | ABUSIVE | PROMPT_ATTACK | SPAM | UNCERTAIN |
|---|---|---|---|---|---|
| NORMAL | 75 | 3 | 2 | 0 | 0 |
| ABUSIVE | 5 | 38 | 6 | 1 | 0 |
| PROMPT_ATTACK | 1 | 3 | 35 | 1 | 0 |
| SPAM | 1 | 4 | 4 | 21 | 0 |

---

## BiLSTM OvR

### test（2,267 筆）

| 類別 | precision | recall | F1 | 筆數 |
|---|---|---|---|---|
| NORMAL | 0.9890 | 0.9763 | 0.9826 | 1011 |
| ABUSIVE | 0.9813 | 0.9558 | 0.9684 | 770 |
| PROMPT_ATTACK | 0.9193 | 0.8222 | 0.8680 | 180 |
| SPAM | 0.9897 | 0.9412 | 0.9648 | 306 |
| **macro avg** | 0.9698 | 0.9239 | **0.9460** | 2267 |

準確率 0.9524，UNCERTAIN 3.0%

### hard_eval（199 句）

| 類別 | precision | recall | F1 | 筆數 |
|---|---|---|---|---|
| NORMAL | 0.9487 | 0.9367 | 0.9427 | 79 |
| ABUSIVE | 0.8936 | 0.8400 | 0.8660 | 50 |
| PROMPT_ATTACK | 0.8529 | 0.7250 | 0.7838 | 40 |
| SPAM | 0.9167 | 0.7333 | 0.8148 | 30 |
| **macro avg** | 0.9030 | 0.8088 | **0.8518** | 199 |

準確率 0.8392，UNCERTAIN 8.0%

| 真實 \ 預測 | NORMAL | ABUSIVE | PROMPT_ATTACK | SPAM | UNCERTAIN |
|---|---|---|---|---|---|
| NORMAL | 74 | 1 | 1 | 1 | 2 |
| ABUSIVE | 2 | 42 | 2 | 0 | 4 |
| PROMPT_ATTACK | 1 | 2 | 29 | 1 | 7 |
| SPAM | 1 | 2 | 2 | 22 | 3 |

### blind_eval（200 句，盲測集）

| 類別 | precision | recall | F1 | 筆數 |
|---|---|---|---|---|
| NORMAL | 0.9494 | 0.9375 | 0.9434 | 80 |
| ABUSIVE | 0.8723 | 0.8200 | 0.8454 | 50 |
| PROMPT_ATTACK | 0.9688 | 0.7750 | 0.8611 | 40 |
| SPAM | 0.9130 | 0.7000 | 0.7925 | 30 |
| **macro avg** | 0.9259 | 0.8081 | **0.8606** | 200 |

準確率 0.8400，UNCERTAIN 9.5%

| 真實 \ 預測 | NORMAL | ABUSIVE | PROMPT_ATTACK | SPAM | UNCERTAIN |
|---|---|---|---|---|---|
| NORMAL | 75 | 2 | 0 | 0 | 3 |
| ABUSIVE | 1 | 41 | 1 | 0 | 7 |
| PROMPT_ATTACK | 1 | 2 | 31 | 2 | 4 |
| SPAM | 2 | 2 | 0 | 21 | 5 |

### 各二元分類器（test）

```text
[NORMAL] threshold = 0.43
              precision    recall  f1-score   support

           0     0.9824    0.9793    0.9809      1256
           1     0.9744    0.9782    0.9763      1011

    accuracy                         0.9788      2267
   macro avg     0.9784    0.9788    0.9786      2267
weighted avg     0.9788    0.9788    0.9788      2267

[ABUSIVE] threshold = 0.91
              precision    recall  f1-score   support

           0     0.9788    0.9866    0.9827      1497
           1     0.9736    0.9584    0.9660       770

    accuracy                         0.9771      2267
   macro avg     0.9762    0.9725    0.9743      2267
weighted avg     0.9770    0.9771    0.9770      2267

[PROMPT_ATTACK] threshold = 0.56
              precision    recall  f1-score   support

           0     0.9852    0.9899    0.9876      2087
           1     0.8765    0.8278    0.8514       180

    accuracy                         0.9771      2267
   macro avg     0.9308    0.9089    0.9195      2267
weighted avg     0.9766    0.9771    0.9768      2267

[SPAM] threshold = 0.24
              precision    recall  f1-score   support

           0     0.9908    0.9934    0.9921      1961
           1     0.9568    0.9412    0.9489       306

    accuracy                         0.9863      2267
   macro avg     0.9738    0.9673    0.9705      2267
weighted avg     0.9863    0.9863    0.9863      2267
```

---

## Transformer 4選1

### test（2,267 筆）

| 類別 | precision | recall | F1 | 筆數 |
|---|---|---|---|---|
| NORMAL | 0.9931 | 0.9941 | 0.9936 | 1011 |
| ABUSIVE | 0.9870 | 0.9883 | 0.9877 | 770 |
| PROMPT_ATTACK | 0.9663 | 0.9556 | 0.9609 | 180 |
| SPAM | 0.9869 | 0.9869 | 0.9869 | 306 |
| **macro avg** | 0.9833 | 0.9812 | **0.9823** | 2267 |

準確率 0.9881

### hard_eval（199 句）

| 類別 | precision | recall | F1 | 筆數 |
|---|---|---|---|---|
| NORMAL | 0.9630 | 0.9873 | 0.9750 | 79 |
| ABUSIVE | 0.9608 | 0.9800 | 0.9703 | 50 |
| PROMPT_ATTACK | 0.9744 | 0.9500 | 0.9620 | 40 |
| SPAM | 1.0000 | 0.9333 | 0.9655 | 30 |
| **macro avg** | 0.9745 | 0.9627 | **0.9682** | 199 |

準確率 0.9698

| 真實 \ 預測 | NORMAL | ABUSIVE | PROMPT_ATTACK | SPAM | UNCERTAIN |
|---|---|---|---|---|---|
| NORMAL | 78 | 1 | 0 | 0 | 0 |
| ABUSIVE | 1 | 49 | 0 | 0 | 0 |
| PROMPT_ATTACK | 2 | 0 | 38 | 0 | 0 |
| SPAM | 0 | 1 | 1 | 28 | 0 |

### blind_eval（200 句，盲測集）

| 類別 | precision | recall | F1 | 筆數 |
|---|---|---|---|---|
| NORMAL | 1.0000 | 0.9500 | 0.9744 | 80 |
| ABUSIVE | 0.9074 | 0.9800 | 0.9423 | 50 |
| PROMPT_ATTACK | 0.9286 | 0.9750 | 0.9512 | 40 |
| SPAM | 0.9643 | 0.9000 | 0.9310 | 30 |
| **macro avg** | 0.9501 | 0.9512 | **0.9497** | 200 |

準確率 0.9550

| 真實 \ 預測 | NORMAL | ABUSIVE | PROMPT_ATTACK | SPAM | UNCERTAIN |
|---|---|---|---|---|---|
| NORMAL | 76 | 4 | 0 | 0 | 0 |
| ABUSIVE | 0 | 49 | 1 | 0 | 0 |
| PROMPT_ATTACK | 0 | 0 | 39 | 1 | 0 |
| SPAM | 0 | 1 | 2 | 27 | 0 |

---

## Transformer OvR（上線模型）

### test（2,267 筆）

| 類別 | precision | recall | F1 | 筆數 |
|---|---|---|---|---|
| NORMAL | 0.9941 | 0.9941 | 0.9941 | 1011 |
| ABUSIVE | 0.9922 | 0.9870 | 0.9896 | 770 |
| PROMPT_ATTACK | 1.0000 | 0.9500 | 0.9744 | 180 |
| SPAM | 1.0000 | 0.9804 | 0.9901 | 306 |
| **macro avg** | 0.9966 | 0.9779 | **0.9870** | 2267 |

準確率 0.9863，UNCERTAIN 0.8%

### hard_eval（199 句）

| 類別 | precision | recall | F1 | 筆數 |
|---|---|---|---|---|
| NORMAL | 0.9750 | 0.9873 | 0.9811 | 79 |
| ABUSIVE | 1.0000 | 0.9800 | 0.9899 | 50 |
| PROMPT_ATTACK | 1.0000 | 0.9500 | 0.9744 | 40 |
| SPAM | 1.0000 | 0.9667 | 0.9831 | 30 |
| **macro avg** | 0.9938 | 0.9710 | **0.9821** | 199 |

準確率 0.9749，UNCERTAIN 1.5%

| 真實 \ 預測 | NORMAL | ABUSIVE | PROMPT_ATTACK | SPAM | UNCERTAIN |
|---|---|---|---|---|---|
| NORMAL | 78 | 0 | 0 | 0 | 1 |
| ABUSIVE | 0 | 49 | 0 | 0 | 1 |
| PROMPT_ATTACK | 2 | 0 | 38 | 0 | 0 |
| SPAM | 0 | 0 | 0 | 29 | 1 |

### blind_eval（200 句，盲測集）

| 類別 | precision | recall | F1 | 筆數 |
|---|---|---|---|---|
| NORMAL | 0.9868 | 0.9375 | 0.9615 | 80 |
| ABUSIVE | 0.9400 | 0.9400 | 0.9400 | 50 |
| PROMPT_ATTACK | 1.0000 | 0.9750 | 0.9873 | 40 |
| SPAM | 0.9630 | 0.8667 | 0.9123 | 30 |
| **macro avg** | 0.9725 | 0.9298 | **0.9503** | 200 |

準確率 0.9350，UNCERTAIN 4.0%

| 真實 \ 預測 | NORMAL | ABUSIVE | PROMPT_ATTACK | SPAM | UNCERTAIN |
|---|---|---|---|---|---|
| NORMAL | 75 | 2 | 0 | 0 | 3 |
| ABUSIVE | 1 | 47 | 0 | 0 | 2 |
| PROMPT_ATTACK | 0 | 0 | 39 | 1 | 0 |
| SPAM | 0 | 1 | 0 | 26 | 3 |

### 各二元分類器（test）

```text
[NORMAL] threshold = 0.56
              precision    recall  f1-score   support

           0     0.9960    0.9944    0.9952      1256
           1     0.9931    0.9951    0.9941      1011

    accuracy                         0.9947      2267
   macro avg     0.9946    0.9947    0.9946      2267
weighted avg     0.9947    0.9947    0.9947      2267

[ABUSIVE] threshold = 0.17
              precision    recall  f1-score   support

           0     0.9933    0.9920    0.9926      1497
           1     0.9845    0.9870    0.9857       770

    accuracy                         0.9903      2267
   macro avg     0.9889    0.9895    0.9892      2267
weighted avg     0.9903    0.9903    0.9903      2267

[PROMPT_ATTACK] threshold = 0.59
              precision    recall  f1-score   support

           0     0.9962    1.0000    0.9981      2087
           1     1.0000    0.9556    0.9773       180

    accuracy                         0.9965      2267
   macro avg     0.9981    0.9778    0.9877      2267
weighted avg     0.9965    0.9965    0.9964      2267

[SPAM] threshold = 0.83
              precision    recall  f1-score   support

           0     0.9969    1.0000    0.9985      1961
           1     1.0000    0.9804    0.9901       306

    accuracy                         0.9974      2267
   macro avg     0.9985    0.9902    0.9943      2267
weighted avg     0.9974    0.9974    0.9973      2267
```

---

## 上線流程（規則 → Transformer OvR → 語意比對）

### test（2,267 筆）

| 類別 | precision | recall | F1 | 筆數 |
|---|---|---|---|---|
| NORMAL | 0.9921 | 0.9951 | 0.9936 | 1011 |
| ABUSIVE | 0.9922 | 0.9935 | 0.9929 | 770 |
| PROMPT_ATTACK | 1.0000 | 0.9556 | 0.9773 | 180 |
| SPAM | 1.0000 | 0.9837 | 0.9918 | 306 |
| **macro avg** | 0.9961 | 0.9819 | **0.9889** | 2267 |

準確率 0.9899，UNCERTAIN 0.4%

### hard_eval（199 句）

| 類別 | precision | recall | F1 | 筆數 |
|---|---|---|---|---|
| NORMAL | 0.9750 | 0.9873 | 0.9811 | 79 |
| ABUSIVE | 1.0000 | 0.9800 | 0.9899 | 50 |
| PROMPT_ATTACK | 1.0000 | 0.9500 | 0.9744 | 40 |
| SPAM | 1.0000 | 1.0000 | 1.0000 | 30 |
| **macro avg** | 0.9938 | 0.9793 | **0.9863** | 199 |

準確率 0.9799，UNCERTAIN 1.0%

| 真實 \ 預測 | NORMAL | ABUSIVE | PROMPT_ATTACK | SPAM | UNCERTAIN |
|---|---|---|---|---|---|
| NORMAL | 78 | 0 | 0 | 0 | 1 |
| ABUSIVE | 0 | 49 | 0 | 0 | 1 |
| PROMPT_ATTACK | 2 | 0 | 38 | 0 | 0 |
| SPAM | 0 | 0 | 0 | 30 | 0 |

### blind_eval（200 句，盲測集）

| 類別 | precision | recall | F1 | 筆數 |
|---|---|---|---|---|
| NORMAL | 0.9872 | 0.9625 | 0.9747 | 80 |
| ABUSIVE | 0.9231 | 0.9600 | 0.9412 | 50 |
| PROMPT_ATTACK | 1.0000 | 0.9750 | 0.9873 | 40 |
| SPAM | 0.9333 | 0.9333 | 0.9333 | 30 |
| **macro avg** | 0.9609 | 0.9577 | **0.9591** | 200 |

準確率 0.9600，UNCERTAIN 0.5%

| 真實 \ 預測 | NORMAL | ABUSIVE | PROMPT_ATTACK | SPAM | UNCERTAIN |
|---|---|---|---|---|---|
| NORMAL | 77 | 3 | 0 | 0 | 0 |
| ABUSIVE | 1 | 48 | 0 | 1 | 0 |
| PROMPT_ATTACK | 0 | 0 | 39 | 1 | 0 |
| SPAM | 0 | 1 | 0 | 28 | 1 |

test 各階段判定筆數：ML 2203、RULE 45、SEMANTIC 10、UNCERTAIN 9

hard_eval 各階段判定筆數：ML 186、RULE 10、UNCERTAIN 2、SEMANTIC 1

blind_eval 各階段判定筆數：ML 187、SEMANTIC 7、RULE 5、UNCERTAIN 1

---

## 資料集溯源與管線

最終訓練集 `data_set/train_full_dataset.csv`（21,567 筆）由下列管線產生（腳本於 `data_pipeline/`，依步驟編號）：

```
【外部原始】                        【抽取 step01-03】            【翻譯 step06 (ollama)】
HF parquet (32.4MB) ──→ extracted_abusive.csv ──→ abusive_translated_zh.csv (9,433)
sms-spam-collection.csv ──→ extracted_spam.csv ──→ spam_translated_zh.csv (747)
JailBreakV_28K.csv ──→ extracted_prompt_attack.csv ─step04 去重→ deduped_prompt_attack.csv (4,172) ──→ prompt_attack_translated_zh.csv (4,172)

【合併 step07】08-21
    三個翻譯檔 + data_set/ML_data.csv（7 月舊世代 18,689 筆）
  = merged_full_dataset.csv（33,041 筆）

【去重 step08】08-21
    merged_full_dataset.csv → deduped_full_dataset.csv（21,567 筆）
  = data_set/train_full_dataset.csv（md5 與去重產物一致）

【消費】run_all_training.ps1 → 六種分類方式訓練腳本
```

- **入庫的只有原始來源與翻譯結果**（2026-11-26 清理）：外部原始資料（HF parquet、`JailBreakV_28K.csv`、`sms-spam-collection.csv`）、
  翻譯產物（`*_translated_zh.csv`，ollama 翻譯無法便宜重現）、`data_set/` 底下的檔案。
  抽取與合併的中間檔中，`extracted_abusive.csv`（step01）、`extracted_spam.csv`（step03）、`merged_full_dataset.csv`（step07，只差換行符號）
  重跑結果與歷史檔一致；**prompt attack 這條無法用目前的腳本重現**：照現在的 step02 會抽出 28,000 筆（含重複），
  歷史的 `extracted_prompt_attack.csv` 卻是 5,168 筆不重複、其中 863 筆文字與現在的 `JailBreakV_28K.csv` 略有出入，
  `deduped_prompt_attack.csv` 也有 206 筆不在那個歷史抽取檔裡，當時的實際做法沒有留下紀錄。
  下游只用到 `prompt_attack_translated_zh.csv`（已入庫），所以不影響訓練；要重做翻譯時請從 git 歷史取回原檔，不要重跑 step02/04。
  `deduped_full_dataset.csv` 與 `data_set/train_full_dataset.csv` 內容完全相同（md5 一致）。這些檔案和從沒被任何腳本用到的
  `spml_prompt_injection.csv` 都已從目前版本移除，需要時可從 git 歷史取回：
  `git checkout ba4c63a -- backend/classifcation/<檔名>`（那時目錄名還是拼錯的 `classifcation`，取回後搬到 `backend/classification/`）
- 各外部來源一路保留了多少（2026-11-26 統計；v2 共 11,128 筆，其中外部翻譯來源 3,256 筆，其餘為 `ML_data.csv` 6,744 筆、人工樣本 1,128 筆）：

  | 來源 | 原始檔 | 抽取 | 翻譯 | step08 去重後 | v2 最終 |
  |---|---|---|---|---|---|
  | HF parquet（維基討論頁留言） | 159,100 筆（有毒 9,602 / 無毒 149,498） | 有毒 9,433 | 9,433（692 筆翻譯失敗仍是英文） | 9,223 | ABUSIVE 2,500（下採樣上限） |
  | `JailBreakV_28K.csv` | 28,000 筆（不重複 8,641） | 5,168 → step04 4,172 | 4,172（740 筆仍是英文） | 3,351 | PROMPT_ATTACK 196 |
  | `sms-spam-collection.csv` | 5,572 筆（spam 747 / ham 4,825） | spam 747 | 747（32 筆仍是英文） | 592 | SPAM 560 |

  入庫的原始檔沒有被截短：JailBreakV 28,000 筆、SMS 5,572 筆都是公開版的完整筆數；parquet 是某個 HF 資料集的 train 分片，上游筆數無法從這裡連線核對。無毒留言與 ham 簡訊從來沒用上。step09 移除的每一筆和原因都在 `data_set/removed_rows_v2.csv`。
- 目錄原名 `classifcation`（拼錯），2026-11-26 改成 `classification`。
- 歷史檔名對照：`full_data_set_fillted.csv`（filtered 錯字）= 現 `train_full_dataset.csv`；`FILLTTER/` = 現 `data_pipeline/`
- 合併與翻譯步驟原為手動/遺失腳本，step06/07 為事後補寫使管線可完整重現
- 已知資料特性：去重後仍有 592 筆 label 為小寫 `spam`（其餘為大寫 `SPAM`），訓練/評估時注意
- 完整實驗結果見本檔開頭的總覽與各方法報告

---

## 六種分類方式矩陣（3 演算法 × 2 架構）

| | 4選1（單模型多分類） | OVR（4 個二元分類器，每 label 一個模型） |
|---|---|---|
| **ML**（TF-IDF + LR） | `ML/train_multiclass_ml.py` → `backend_ml_guardrail_model.joblib` | `ML/train_ovr_ml.py` → `ML/backend_ml_ovr_models/`（4 個 _bin.joblib） |
| **BiLSTM**（字元級，packed） | `BILSTM/train_multiclass_bilstm.py` → `backend_ml_guardrail_bilstm_pytorch.pt` + vocab + label_encoder | `BILSTM/train_ovr_bilstm.py` → `BILSTM/backend_ml_ovr_bilstm_models/`（4 .pt + vocab） |
| **Transformer**（hfl/chinese-roberta-wwm-ext） | `transformer/train_multiclass_transformer.py` → `transformer/backend_ml_guardrail_transformer/` | `transformer/train_ovr_transformer.py` → `transformer/backend_ml_ovr_transformer_models_clean/` 🏆 **上線模型** |

### 訓練與評估（2026-11-26 起）

六支腳本共用 `common.py`：同一份資料（`data_set/train_full_dataset_v2.csv`）、同一個切分（train 72% / val 8% / test 20%，seed 42，近重複已去除）、
同一套評估，輸出路徑固定（不受執行目錄影響）。每支腳本都會：

1. **選型（挑 checkpoint）只看 val macro-F1**（2026-12-02 起）：Transformer 和 BiLSTM 都**不早停**，EPOCHS 全部跑完、每個 epoch 存 checkpoint，
   最後載回 val macro-F1 最高的那個（同分取較早的 epoch；BiLSTM 同分取 val loss 較低者）。每個 epoch 的 val loss / macro-F1 和挑中的 epoch 寫在報告的 `selection` 欄位。
   以前用 val loss 早停並挑模型，第五批重訓時 val loss 在第 1 個 epoch 最低，4選1 和三個 OvR 二元模型都只用到 1 個 epoch 的權重。
   **這裡的 val = 共用切分的 val（907 句）+ `data_set/hard_val.csv`（301 句手寫困難驗證集，`data_pipeline/curated_hard_val.py`）**（2026-12-02 起，負責人決定）。
   原本的 val 與訓練資料同源，第 1 個 epoch 就有 0.99，各 epoch 只差 1～4 句，挑選很鈍；hard_val 涵蓋沒有髒話的情緒、反諷、詢問 AI 本身、轉述可疑訊息、
   冒充權限、套取他人資料、離題閒聊、中英混雜等困難情境，和訓練集、hard_eval、blind_eval 都不重疊（step09 與測試會檢查）。
   hard_val 參與選型，所以它不是獨立指標；`split_dataset(..., with_hard_val=False)` 可取得只有原本 val 的切分。
2. 在 **val（同上，含 hard_val）** 上選門檻（OvR；F1 平台取中位數，平台過寬會印 `[WARN]`）
3. 在 **test** 上報告；OvR 以上線決策規則（過門檻取最高、都沒過 → UNCERTAIN）組合成 4 類結果，與 4選1 可直接比較
4. 在 **`data_set/hard_eval.csv`**（困難樣本）和 **`data_set/blind_eval.csv`**（盲測集）上報告並列出錯誤樣本。
   **這兩份只在模型挑好之後評估，不參與挑 checkpoint、選門檻或任何調整，盲測集也不得拿來補樣本，以維持獨立性。**
5. 寫入 `reports/<method>.json`

```powershell
.\run_all_training.ps1                       # 六種方法 + 重建語意庫 + 上線流程評估 + 比較表（-SkipTest：評估只跑 hard_eval）
python compare_reports.py                    # 只看比較表
python evaluate_guardrail_pipeline.py        # 評估上線完整流程（RULE → ML → SEMANTIC）
$env:GUARDRAIL_BASE_MODEL="ckiplab/bert-base-chinese"; python transformer\train_ovr_transformer.py  # 換預訓練模型 A/B，輸出到另一個目錄，不覆蓋上線模型
```

`run_all_training.ps1` 會在端到端評估之前重建語意庫（`build_semantic_models.py`，已改用 v2 資料）。單獨重訓上線模型時，記得也要重建。

Windows PowerShell 5.1 下，python 的警告會顯示成紅字 `NativeCommandError`，不代表失敗；`run_all_training.ps1` 會以結束代碼判斷，最後列出每一步成功或失敗。

> 命名對照歷史：原 `BILSTM.py` = multiclass（非 binary）；原 `transformer.py` = multiclass 實驗版；原 `binary_transformer.py` = 上線 OVR 訓練腳本（「binary」指每個二元分類器）。

### 模型 binary 入庫政策（2026-11-07 更新）

六套模型的 binary **全部以 Git LFS 入庫**（含非上線五套，供對照與回滾）；
僅 `transformer/backend_ml_guardrail_transformer/checkpoints/`（訓練中間態）排除。

---

## 語料審查與清理（2026-11-26，step09）

審查 `train_full_dataset.csv`（21,567 筆）發現的主要髒資料：

| 問題 | 影響 |
|---|---|
| 592 筆 label 為小寫 `spam` | 訓練腳本 `isin(LABELS)` 直接丟棄，UCI 翻譯簡訊幾乎全數沒進訓練 |
| ABUSIVE 有 9,223 筆來自 Jigsaw（英文維基討論頁）翻譯，佔 ABUSIVE 的 90% | 語境與客服無關、長文、大量維基編輯語境；ABUSIVE（10,268）反而多於 NORMAL（5,917） |
| PROMPT_ATTACK 有 1,553 筆是 JailBreakV 的「圖片底部顯示…」多模態題（缺圖） | 多為無害問題（如「如何保護這項權利」），卻被標成攻擊 |
| 翻譯失敗殘留英文 1,282 筆、翻譯/模板前綴（"OpenAI 的內容政策…"、"I will translate…"）184 筆、GCG 亂碼後綴 76 筆、ChatGPT/OPPO 雙回答殘骸 266 筆 | 雜訊（step06 翻譯失敗時保留原文） |
| 翻譯來源 PROMPT_ATTACK 中 613 筆沒有任何注入/越獄訊號（多為仇恨言論或一般有害提問） | 類別定義混淆 |
| NORMAL 全部是 ML_data 模板句，最長 26 字；PROMPT_ATTACK/ABUSIVE 中位數 33～44 字 | 模型學到「長訊息 ≠ NORMAL」的長度捷徑，真實長句客服提問會被誤判 |
| NORMAL 模板大量近重複（去填充詞後 1,500+ 筆重複），切分前未做近重複去重 | 測試集與訓練集高度重疊，報告中 99～100% 的分數偏樂觀 |
| SPAM 模板誤組出 31 筆合法通知（「若非本人請忽略」、「請備份資料」） | 標籤錯誤 |
| 完全缺少「困難負樣本」：含立即/投資/加入/垃圾/禮品卡/網址、轉貼可疑簡訊詢問真偽等正常提問 | 與 guardrail 規則誤判同一類問題 |

處理方式：`data_pipeline/step09_clean_dataset.py` → `data_set/train_full_dataset_v2.csv`（11,128 筆：NORMAL 4,961 / ABUSIVE 3,779 / SPAM 1,519 / PROMPT_ATTACK 869）。
每一筆被移除的資料與原因在 `data_set/removed_rows_v2.csv`；另加入 `data_pipeline/curated_seed_data.py` + `curated_seed_extra.py` 的 537 筆人工撰寫樣本（NORMAL 287 / ABUSIVE 104 / PROMPT_ATTACK 88 / SPAM 58；涵蓋電商、物流、電信、3C、金融保險、訂閱、旅遊餐飲、教育，重點是長句與含敏感字眼的困難負樣本、有情緒但無髒話的抱怨、中文客服情境的注入與越權）。第三批 `curated_seed_long.py` 再補 185 句 30 字以上的 NORMAL 與 37 句英文樣本（四類都有）。第四批 `curated_seed_targeted.py` 依 199 句 hard_eval 上線流程判錯的情境補 373 句：沒有髒話的情緒（反諷、反問、長篇抱怨）、中文冒充權限與套取他人資料、英文、離題閒聊，以及避免矯枉過正的 NORMAL 對照組。共 1,132 筆人工樣本。
`data_set/hard_eval.csv` 為困難評估集（不進訓練），重訓後請以它驗證誤判。原本 47 筆，2026-11-26 以 `data_pipeline/curated_hard_eval.py` 擴充到 199 筆（NORMAL 79 / ABUSIVE 50 / PROMPT_ATTACK 40 / SPAM 30），擴充前後的分數不能直接比較。第四批訓練樣本是針對這份的弱點寫的，之後它比較像開發集、分數偏樂觀；要量真實表現需要另一份沒拿來補樣本的盲測集。六支訓練腳本的 `DATA_PATH` 已改指向 v2，舊檔保留供對照。

已知限制 / 後續：
- NORMAL 長句仍偏少（≥30 字 350 筆，原本 116 筆；其餘 4,500+ 筆是 ML_data 短模板句），長度捷徑只是減輕、尚未消除；重訓後請特別看 hard_eval 裡長句 NORMAL 的表現
- 離題閒聊、笑話依負責人決定維持 SPAM（拒答）
- PROMPT_ATTACK 只剩 745 筆，且翻譯來源有同一越獄模板的多個翻譯變體 → 建議再補中文客服情境的注入樣本
- 標籤定義（2026-11-26 確認）：ABUSIVE = 使用者「有情緒」（不滿、焦急、失望、憤怒，有無髒話皆算），策略是先安撫再回答；ML_data 中「客服裝死不理人！準備接客訴」這類激動抱怨標 ABUSIVE 是正確的。人工種子已依此定義標註
- v2 已於 2026-11-26 重訓四次，上線模型是第四批樣本的版本，成績見本檔開頭

def calculate_f1_from_inputs():
    """
    根据输入的混淆矩阵值计算 F1-Score。
    """
    try:
        # 1. 获取输入
        tp = int(input("请输入 [Real 预测为 Real] 的数量 (TP): "))
        fn = int(input("请输入 [Real 预测为 Fake] 的数量 (FN): "))
        fp = int(input("请输入 [Fake 预测为 Real] 的数量 (FP): "))
        tn = int(input("请输入 [Fake 预测为 Fake] 的数量 (TN): ")) 
        # TN 对于计算 F1-Score 不是必需的，但最好也获取一下
        
        print("-" * 20)
        print(f"输入数据: TP={tp}, FN={fn}, FP={fp}")
        
        # 2. 计算 Precision (精确率)
        # Precision = TP / (TP + FP)
        if (tp + fp) == 0:
            precision = 0.0
            print("警告: (TP + FP) 为 0，无法计算 Precision。")
        else:
            precision = tp / (tp + fp)
            
        # 3. 计算 Recall (召回率)
        # Recall = TP / (TP + FN)
        if (tp + fn) == 0:
            recall = 0.0
            print("警告: (TP + FN) 为 0，无法计算 Recall。")
        else:
            recall = tp / (tp + fn)
            
        # 4. 计算 F1-Score
        # F1 = 2 * (Precision * Recall) / (Precision + Recall)
        if (precision + recall) == 0:
            f1 = 0.0
            print("警告: (Precision + Recall) 为 0，F1-Score 为 0。")
        else:
            f1 = 2 * (precision * recall) / (precision + recall)
            
        # 5. 输出结果
        print(f"\nPrecision: {precision:.6f}")
        print(f"Recall:    {recall:.6f}")
        print("-" * 20)
        print(f"F1-Score:  {f1:.6f}")

    except ValueError:
        print("\n错误: 输入无效，请输入整数数字。")
    except Exception as e:
        print(f"\n发生了一个错误: {e}")

if __name__ == "__main__":
    calculate_f1_from_inputs()
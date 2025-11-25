import matplotlib.pyplot as plt

def plot_train_test_with_accuracy(
    Y_train, Y_test,
    encoder,
    acc_train, acc_test,
    train_loss, test_loss
):
    classes = list(encoder.classes_)
    train_counts = [sum(Y_train == encoder.transform([c])[0]) for c in classes]
    test_counts  = [sum(Y_test  == encoder.transform([c])[0]) for c in classes]

    x = range(len(classes))
    fig, ax1 = plt.subplots(figsize=(10,6))

    # ===== Bar biểu diễn Train/Test =====
    ax1.bar(x, train_counts, label='Train', color='skyblue')
    ax1.bar(x, test_counts, bottom=train_counts, label='Test', color='lightgreen')

    ax1.set_xticks(x)
    ax1.set_xticklabels(classes)
    ax1.set_xlabel('Class')
    ax1.set_ylabel('Số lượng ảnh')
    ax1.set_title('Phân bố ảnh Train/Test – Accuracy & Loss')

    total_max = max([train_counts[i] + test_counts[i] for i in range(len(classes))])

    # ===== Accuracy line =====
    ax1.plot(x, [total_max * acc_train]*len(classes),
             color='blue', linestyle='--', label=f'Accuracy Train: {acc_train:.2f}')
    ax1.plot(x, [total_max * acc_test]*len(classes),
             color='green', linestyle='--', label=f'Accuracy Test: {acc_test:.2f}')

    # ===== SECONDARY AXIS CHO LOSS =====
    ax2 = ax1.twinx()
    ax2.set_ylabel("Loss")

    ax2.plot(x, [train_loss]*len(classes),
             color='red', linestyle='-.', label=f'Train Loss: {train_loss:.2f}')
    ax2.plot(x, [test_loss]*len(classes),
             color='orange', linestyle='-.', label=f'Test Loss: {test_loss:.2f}')

    # Gom legend từ cả 2 axis
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right')

    plt.tight_layout()
    plt.show()

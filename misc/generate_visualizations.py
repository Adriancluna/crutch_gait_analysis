#!/usr/bin/env python3
"""
CrutchGuard Algorithm Visualizations
Generates visual explanations of the algorithms used in the application.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
import os

# Create output directory
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.size'] = 10
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12


def create_knn_visualization():
    """
    Visualize how the KNN algorithm recommends crutch settings based on height.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # === Left Plot: Training Data Distribution ===
    ax1 = axes[0]

    # Simulated training data (height vs grip height recommendation)
    np.random.seed(42)
    heights = np.concatenate([
        np.random.normal(155, 5, 20),  # Shorter users
        np.random.normal(170, 5, 30),  # Average users
        np.random.normal(185, 5, 20),  # Taller users
    ])

    # Grip height is roughly 82% of height (wrist height) with some variation
    grip_heights = heights * 0.82 + np.random.normal(0, 2, len(heights))

    # Color by height group
    colors = ['#3498db' if h < 162 else '#2ecc71' if h < 178 else '#e74c3c' for h in heights]

    ax1.scatter(heights, grip_heights, c=colors, s=80, alpha=0.7, edgecolors='white', linewidth=1)

    # Add trend line
    z = np.polyfit(heights, grip_heights, 1)
    p = np.poly1d(z)
    x_line = np.linspace(145, 195, 100)
    ax1.plot(x_line, p(x_line), 'k--', alpha=0.5, linewidth=2, label='Clinical Formula')

    ax1.set_xlabel('User Height (cm)')
    ax1.set_ylabel('Recommended Grip Height (cm)')
    ax1.set_title('KNN Training Data: Height → Grip Height')

    # Legend
    legend_elements = [
        mpatches.Patch(color='#3498db', label='Shorter (<162cm)'),
        mpatches.Patch(color='#2ecc71', label='Average (162-178cm)'),
        mpatches.Patch(color='#e74c3c', label='Taller (>178cm)'),
        plt.Line2D([0], [0], color='k', linestyle='--', label='Clinical Formula')
    ]
    ax1.legend(handles=legend_elements, loc='lower right')
    ax1.set_xlim(145, 195)
    ax1.set_ylim(115, 165)

    # === Right Plot: KNN Prediction Example ===
    ax2 = axes[1]

    # Show a new user point and its K nearest neighbors
    new_height = 172
    new_grip_predicted = new_height * 0.82

    # Plot training data (faded)
    ax2.scatter(heights, grip_heights, c='lightgray', s=60, alpha=0.5, edgecolors='white')

    # Find K=5 nearest neighbors
    distances = np.abs(heights - new_height)
    k_nearest_idx = np.argsort(distances)[:5]

    # Highlight nearest neighbors
    ax2.scatter(heights[k_nearest_idx], grip_heights[k_nearest_idx],
                c='#3498db', s=120, alpha=0.8, edgecolors='navy', linewidth=2,
                label=f'K=5 Nearest Neighbors')

    # Draw lines from new point to neighbors
    for idx in k_nearest_idx:
        ax2.plot([new_height, heights[idx]], [new_grip_predicted, grip_heights[idx]],
                 'b-', alpha=0.3, linewidth=1)

    # Plot new user
    ax2.scatter([new_height], [new_grip_predicted], c='#e74c3c', s=200,
                marker='*', edgecolors='darkred', linewidth=2, zorder=5,
                label=f'New User (Height={new_height}cm)')

    # Calculate and show prediction
    predicted_grip = np.mean(grip_heights[k_nearest_idx])
    ax2.axhline(y=predicted_grip, color='#e74c3c', linestyle='--', alpha=0.7)
    ax2.annotate(f'Predicted Grip: {predicted_grip:.1f}cm',
                 xy=(new_height, predicted_grip), xytext=(180, predicted_grip + 3),
                 fontsize=11, color='#e74c3c',
                 arrowprops=dict(arrowstyle='->', color='#e74c3c', alpha=0.7))

    ax2.set_xlabel('User Height (cm)')
    ax2.set_ylabel('Grip Height (cm)')
    ax2.set_title('KNN Prediction: Finding Similar Users')
    ax2.legend(loc='lower right')
    ax2.set_xlim(145, 195)
    ax2.set_ylim(115, 165)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'knn_visualization.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("Created: knn_visualization.png")


def create_hybrid_recommender_flow():
    """
    Visualize the hybrid recommendation system flow.
    """
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis('off')

    # Colors
    blue = '#2E3A7D'
    green = '#27ae60'
    orange = '#f39c12'
    gray = '#7f8c8d'

    # Title
    ax.text(5, 9.5, 'Hybrid Recommendation System', fontsize=16, fontweight='bold',
            ha='center', va='center')

    # Input box
    input_box = mpatches.FancyBboxPatch((0.5, 7.5), 2, 1, boxstyle="round,pad=0.05",
                                         facecolor='#ecf0f1', edgecolor=blue, linewidth=2)
    ax.add_patch(input_box)
    ax.text(1.5, 8, 'User Height\n(cm)', ha='center', va='center', fontsize=10)

    # Arrow from input
    ax.annotate('', xy=(4, 8), xytext=(2.5, 8),
                arrowprops=dict(arrowstyle='->', color=gray, lw=2))

    # Decision diamond
    diamond = plt.Polygon([(5, 8.5), (5.8, 8), (5, 7.5), (4.2, 8)],
                          facecolor='#fff3cd', edgecolor=orange, linewidth=2)
    ax.add_patch(diamond)
    ax.text(5, 8, 'Height in\nKNN Range?\n(150-190cm)', ha='center', va='center', fontsize=8)

    # Yes path - KNN
    ax.annotate('', xy=(5, 6.5), xytext=(5, 7.5),
                arrowprops=dict(arrowstyle='->', color=green, lw=2))
    ax.text(5.3, 7, 'Yes', fontsize=9, color=green)

    knn_box = mpatches.FancyBboxPatch((3.5, 5.5), 3, 1, boxstyle="round,pad=0.05",
                                       facecolor='#d5f4e6', edgecolor=green, linewidth=2)
    ax.add_patch(knn_box)
    ax.text(5, 6, 'KNN Model\nFind K=5 similar users', ha='center', va='center', fontsize=10)

    # No path - Clinical
    ax.annotate('', xy=(8, 8), xytext=(5.8, 8),
                arrowprops=dict(arrowstyle='->', color='#e74c3c', lw=2))
    ax.text(6.9, 8.2, 'No', fontsize=9, color='#e74c3c')

    clinical_box = mpatches.FancyBboxPatch((7, 7.5), 2.5, 1, boxstyle="round,pad=0.05",
                                            facecolor='#fadbd8', edgecolor='#e74c3c', linewidth=2)
    ax.add_patch(clinical_box)
    ax.text(8.25, 8, 'Clinical Formula\nGrip = Height × 0.82', ha='center', va='center', fontsize=9)

    # Confidence check
    ax.annotate('', xy=(5, 4.5), xytext=(5, 5.5),
                arrowprops=dict(arrowstyle='->', color=gray, lw=2))

    conf_diamond = plt.Polygon([(5, 4.5), (5.8, 4), (5, 3.5), (4.2, 4)],
                               facecolor='#fff3cd', edgecolor=orange, linewidth=2)
    ax.add_patch(conf_diamond)
    ax.text(5, 4, 'Confidence\n> 80%?', ha='center', va='center', fontsize=9)

    # High confidence - use KNN
    ax.annotate('', xy=(3, 4), xytext=(4.2, 4),
                arrowprops=dict(arrowstyle='->', color=green, lw=2))
    ax.text(3.5, 4.2, 'Yes', fontsize=9, color=green)

    use_knn = mpatches.FancyBboxPatch((1, 3.5), 2, 1, boxstyle="round,pad=0.05",
                                       facecolor='#d5f4e6', edgecolor=green, linewidth=2)
    ax.add_patch(use_knn)
    ax.text(2, 4, 'Use KNN\nResult', ha='center', va='center', fontsize=10)

    # Low confidence - blend
    ax.annotate('', xy=(7, 4), xytext=(5.8, 4),
                arrowprops=dict(arrowstyle='->', color=orange, lw=2))
    ax.text(6.5, 4.2, 'No', fontsize=9, color=orange)

    blend_box = mpatches.FancyBboxPatch((7, 3.5), 2.5, 1, boxstyle="round,pad=0.05",
                                         facecolor='#fef9e7', edgecolor=orange, linewidth=2)
    ax.add_patch(blend_box)
    ax.text(8.25, 4, 'Blend KNN +\nClinical Formula', ha='center', va='center', fontsize=9)

    # Arrows to final output
    ax.annotate('', xy=(5, 2), xytext=(2, 3.5),
                arrowprops=dict(arrowstyle='->', color=gray, lw=2))
    ax.annotate('', xy=(5, 2), xytext=(8.25, 3.5),
                arrowprops=dict(arrowstyle='->', color=gray, lw=2))
    ax.annotate('', xy=(5, 2.5), xytext=(8.25, 7.5),
                arrowprops=dict(arrowstyle='->', color=gray, lw=2,
                               connectionstyle="arc3,rad=0.3"))

    # Final output
    output_box = mpatches.FancyBboxPatch((3.5, 1), 3, 1, boxstyle="round,pad=0.05",
                                          facecolor=blue, edgecolor=blue, linewidth=2)
    ax.add_patch(output_box)
    ax.text(5, 1.5, 'Recommended Settings\nGrip Position + Overall Length',
            ha='center', va='center', fontsize=10, color='white', fontweight='bold')

    plt.savefig(os.path.join(OUTPUT_DIR, 'hybrid_recommender_flow.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("Created: hybrid_recommender_flow.png")


def create_angle_evaluation_chart():
    """
    Visualize the threshold ranges for angle evaluation.
    """
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))

    # Color scheme
    green = '#27ae60'
    yellow = '#f1c40f'
    red = '#e74c3c'

    # === Elbow Angle ===
    ax1 = axes[0]
    angles = np.linspace(120, 180, 200)

    # Create colored regions
    ax1.axvspan(120, 140, alpha=0.3, color=red, label='Critical (Too Bent)')
    ax1.axvspan(140, 150, alpha=0.3, color=yellow, label='Warning')
    ax1.axvspan(150, 160, alpha=0.3, color=green, label='Optimal')
    ax1.axvspan(160, 170, alpha=0.3, color=yellow)
    ax1.axvspan(170, 180, alpha=0.3, color=red, label='Critical (Too Straight)')

    # Add vertical lines at thresholds
    for thresh in [140, 150, 160, 170]:
        ax1.axvline(x=thresh, color='gray', linestyle='--', alpha=0.5)

    # Labels
    ax1.text(130, 0.5, 'Too\nBent', ha='center', va='center', fontsize=10, color=red)
    ax1.text(155, 0.5, 'Optimal\n15-30° bend', ha='center', va='center', fontsize=10, color=green, fontweight='bold')
    ax1.text(175, 0.5, 'Too\nStraight', ha='center', va='center', fontsize=10, color=red)

    ax1.set_xlim(120, 180)
    ax1.set_ylim(0, 1)
    ax1.set_xlabel('Elbow Angle (degrees)')
    ax1.set_title('Elbow Angle Evaluation')
    ax1.set_yticks([])
    ax1.legend(loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=8)

    # === Trunk Lean ===
    ax2 = axes[1]

    ax2.axvspan(-25, -15, alpha=0.3, color=red)
    ax2.axvspan(-15, -8, alpha=0.3, color=yellow)
    ax2.axvspan(-8, 8, alpha=0.3, color=green)
    ax2.axvspan(8, 15, alpha=0.3, color=yellow)
    ax2.axvspan(15, 25, alpha=0.3, color=red)

    for thresh in [-15, -8, 8, 15]:
        ax2.axvline(x=thresh, color='gray', linestyle='--', alpha=0.5)

    ax2.axvline(x=0, color='black', linestyle='-', alpha=0.3, linewidth=2)

    ax2.text(-20, 0.5, 'Backward\nLean', ha='center', va='center', fontsize=10, color=red)
    ax2.text(0, 0.5, 'Upright\n(Optimal)', ha='center', va='center', fontsize=10, color=green, fontweight='bold')
    ax2.text(20, 0.5, 'Forward\nLean', ha='center', va='center', fontsize=10, color=red)

    ax2.set_xlim(-25, 25)
    ax2.set_ylim(0, 1)
    ax2.set_xlabel('Trunk Lean Angle (degrees)')
    ax2.set_title('Trunk Lean Evaluation')
    ax2.set_yticks([])

    # === Asymmetry ===
    ax3 = axes[2]

    ax3.axvspan(0, 5, alpha=0.3, color=green)
    ax3.axvspan(5, 10, alpha=0.3, color=yellow)
    ax3.axvspan(10, 20, alpha=0.3, color=red)

    for thresh in [5, 10]:
        ax3.axvline(x=thresh, color='gray', linestyle='--', alpha=0.5)

    ax3.text(2.5, 0.5, 'Balanced', ha='center', va='center', fontsize=10, color=green, fontweight='bold')
    ax3.text(7.5, 0.5, 'Mild\nAsymmetry', ha='center', va='center', fontsize=10, color=yellow)
    ax3.text(15, 0.5, 'Significant\nAsymmetry', ha='center', va='center', fontsize=10, color=red)

    ax3.set_xlim(0, 20)
    ax3.set_ylim(0, 1)
    ax3.set_xlabel('Left/Right Difference (degrees)')
    ax3.set_title('Arm Asymmetry Evaluation')
    ax3.set_yticks([])

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'angle_evaluation_thresholds.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("Created: angle_evaluation_thresholds.png")


def create_one_euro_filter_visualization():
    """
    Visualize how the One Euro Filter smooths noisy landmark data.
    """
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))

    # Generate sample noisy signal (simulating jittery pose landmarks)
    np.random.seed(42)
    t = np.linspace(0, 5, 150)  # 5 seconds at 30fps

    # True signal (smooth elbow angle during movement)
    true_signal = 150 + 10 * np.sin(2 * np.pi * 0.5 * t)  # Oscillating around 150°

    # Noisy measurement (what MediaPipe might output)
    noise = np.random.normal(0, 5, len(t))
    noisy_signal = true_signal + noise

    # Simple moving average filter
    window = 5
    ma_signal = np.convolve(noisy_signal, np.ones(window)/window, mode='same')

    # Simulated One Euro Filter (adaptive smoothing)
    # More smoothing when still, less when moving fast
    one_euro = np.zeros_like(noisy_signal)
    one_euro[0] = noisy_signal[0]

    for i in range(1, len(noisy_signal)):
        # Calculate speed (derivative)
        speed = abs(noisy_signal[i] - one_euro[i-1])
        # Adaptive alpha: higher speed = higher alpha (less smoothing)
        min_cutoff = 1.0
        beta = 0.007
        cutoff = min_cutoff + beta * speed
        alpha = min(1.0, 2 * np.pi * cutoff / (2 * np.pi * cutoff + 30))  # 30 fps
        # Apply filter
        one_euro[i] = alpha * noisy_signal[i] + (1 - alpha) * one_euro[i-1]

    # === Top plot: Raw vs Filtered ===
    ax1 = axes[0]
    ax1.plot(t, noisy_signal, 'r-', alpha=0.4, linewidth=1, label='Raw MediaPipe Output')
    ax1.plot(t, true_signal, 'g--', alpha=0.8, linewidth=2, label='True Movement')
    ax1.plot(t, one_euro, 'b-', alpha=0.9, linewidth=2, label='One Euro Filtered')

    ax1.set_xlabel('Time (seconds)')
    ax1.set_ylabel('Elbow Angle (degrees)')
    ax1.set_title('One Euro Filter: Smoothing Noisy Pose Data')
    ax1.legend(loc='upper right')
    ax1.set_xlim(0, 5)
    ax1.grid(True, alpha=0.3)

    # === Bottom plot: Comparison of filters ===
    ax2 = axes[1]
    ax2.plot(t, noisy_signal, 'r-', alpha=0.3, linewidth=1, label='Raw Signal')
    ax2.plot(t, ma_signal, 'orange', alpha=0.8, linewidth=2, label=f'Moving Average (window={window})')
    ax2.plot(t, one_euro, 'b-', alpha=0.9, linewidth=2, label='One Euro Filter (Adaptive)')
    ax2.plot(t, true_signal, 'g--', alpha=0.5, linewidth=2, label='Ground Truth')

    ax2.set_xlabel('Time (seconds)')
    ax2.set_ylabel('Elbow Angle (degrees)')
    ax2.set_title('Filter Comparison: Moving Average vs One Euro')
    ax2.legend(loc='upper right')
    ax2.set_xlim(0, 5)
    ax2.grid(True, alpha=0.3)

    # Add annotation explaining the benefit
    ax2.annotate('One Euro adapts:\nless lag during fast movement,\nmore smoothing when still',
                 xy=(2.5, 145), fontsize=9, style='italic',
                 bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'one_euro_filter.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("Created: one_euro_filter.png")


def create_gait_phase_visualization():
    """
    Visualize the gait phase detection states and transitions.
    """
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 10)
    ax.axis('off')

    # Colors
    colors = {
        'standing': '#3498db',
        'weight_l': '#27ae60',
        'weight_r': '#2ecc71',
        'double': '#f39c12',
        'swing': '#e74c3c'
    }

    # Title
    ax.text(7, 9.5, 'Gait Phase Detection State Machine', fontsize=16, fontweight='bold', ha='center')

    # State positions
    positions = {
        'standing': (7, 7),
        'weight_l': (3, 4.5),
        'weight_r': (11, 4.5),
        'double': (7, 4.5),
        'swing': (7, 2)
    }

    # Draw states
    def draw_state(name, pos, label, color):
        circle = plt.Circle(pos, 1, facecolor=color, edgecolor='black', linewidth=2, alpha=0.8)
        ax.add_patch(circle)
        ax.text(pos[0], pos[1], label, ha='center', va='center', fontsize=9,
                fontweight='bold', color='white', wrap=True)

    draw_state('standing', positions['standing'], 'STANDING', colors['standing'])
    draw_state('weight_l', positions['weight_l'], 'WEIGHT\nBEARING\nLEFT', colors['weight_l'])
    draw_state('weight_r', positions['weight_r'], 'WEIGHT\nBEARING\nRIGHT', colors['weight_r'])
    draw_state('double', positions['double'], 'DOUBLE\nSUPPORT', colors['double'])
    draw_state('swing', positions['swing'], 'SWING\nPHASE', colors['swing'])

    # Draw transitions with arrows
    def draw_arrow(start, end, label, offset=(0, 0), color='gray'):
        # Calculate direction
        dx = end[0] - start[0]
        dy = end[1] - start[1]
        length = np.sqrt(dx**2 + dy**2)

        # Shorten to not overlap with circles
        start_adj = (start[0] + dx/length * 1.1, start[1] + dy/length * 1.1)
        end_adj = (end[0] - dx/length * 1.1, end[1] - dy/length * 1.1)

        ax.annotate('', xy=end_adj, xytext=start_adj,
                   arrowprops=dict(arrowstyle='->', color=color, lw=1.5))

        mid = ((start[0] + end[0])/2 + offset[0], (start[1] + end[1])/2 + offset[1])
        ax.text(mid[0], mid[1], label, fontsize=8, ha='center', va='center',
               bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    # Transitions from STANDING
    draw_arrow(positions['standing'], positions['weight_l'], 'Left foot\nforward', offset=(-0.5, 0.3))
    draw_arrow(positions['standing'], positions['weight_r'], 'Right foot\nforward', offset=(0.5, 0.3))

    # Transitions to DOUBLE SUPPORT
    draw_arrow(positions['weight_l'], positions['double'], 'Both feet\ngrounded', offset=(-0.3, 0.5))
    draw_arrow(positions['weight_r'], positions['double'], 'Both feet\ngrounded', offset=(0.3, 0.5))

    # Transitions to SWING
    draw_arrow(positions['double'], positions['swing'], 'One foot\nlifted', offset=(0.8, 0))

    # Transitions from SWING back to weight bearing
    draw_arrow(positions['swing'], positions['weight_l'], 'Left foot\nlands', offset=(-1.2, -0.3))
    draw_arrow(positions['swing'], positions['weight_r'], 'Right foot\nlands', offset=(1.2, -0.3))

    # Transitions back to STANDING
    draw_arrow(positions['weight_l'], positions['standing'], 'Feet\ntogether', offset=(-1.2, 0))
    draw_arrow(positions['weight_r'], positions['standing'], 'Feet\ntogether', offset=(1.2, 0))

    # Legend
    ax.text(1, 1, 'Detection based on:', fontsize=10, fontweight='bold')
    ax.text(1, 0.5, '• Ankle positions (Y-coordinate)\n• Foot separation distance\n• Hip-to-ankle angles',
            fontsize=9, va='top')

    # Analysis note
    note_box = mpatches.FancyBboxPatch((9, 0.2), 4.5, 1.3, boxstyle="round,pad=0.1",
                                        facecolor='#f0f0f0', edgecolor='gray', linewidth=1)
    ax.add_patch(note_box)
    ax.text(11.25, 0.85, 'Weight-bearing phases are most\nimportant for crutch analysis\n(when load is on the crutches)',
            fontsize=9, ha='center', va='center', style='italic')

    plt.savefig(os.path.join(OUTPUT_DIR, 'gait_phase_detection.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("Created: gait_phase_detection.png")


def create_mediapipe_landmarks_diagram():
    """
    Visualize which MediaPipe landmarks are used for measurements.
    """
    fig, ax = plt.subplots(figsize=(10, 12))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 12)
    ax.axis('off')

    # Title
    ax.text(5, 11.5, 'MediaPipe Pose Landmarks Used', fontsize=16, fontweight='bold', ha='center')

    # Draw stick figure
    # Head
    head = plt.Circle((5, 10), 0.4, facecolor='#bdc3c7', edgecolor='black', linewidth=2)
    ax.add_patch(head)
    ax.text(5, 10, '0', ha='center', va='center', fontsize=8, fontweight='bold')

    # Body landmarks with positions
    landmarks = {
        'L Shoulder': (4, 9, '#3498db', 11),
        'R Shoulder': (6, 9, '#3498db', 12),
        'L Elbow': (3, 7.5, '#e74c3c', 13),
        'R Elbow': (7, 7.5, '#e74c3c', 14),
        'L Wrist': (2.5, 6, '#9b59b6', 15),
        'R Wrist': (7.5, 6, '#9b59b6', 16),
        'L Hip': (4.3, 6, '#27ae60', 23),
        'R Hip': (5.7, 6, '#27ae60', 24),
        'L Knee': (4, 4, '#f39c12', 25),
        'R Knee': (6, 4, '#f39c12', 26),
        'L Ankle': (3.8, 2, '#1abc9c', 27),
        'R Ankle': (6.2, 2, '#1abc9c', 28),
    }

    # Draw connections (skeleton)
    connections = [
        ('L Shoulder', 'R Shoulder'),
        ('L Shoulder', 'L Elbow'), ('L Elbow', 'L Wrist'),
        ('R Shoulder', 'R Elbow'), ('R Elbow', 'R Wrist'),
        ('L Shoulder', 'L Hip'), ('R Shoulder', 'R Hip'),
        ('L Hip', 'R Hip'),
        ('L Hip', 'L Knee'), ('L Knee', 'L Ankle'),
        ('R Hip', 'R Knee'), ('R Knee', 'R Ankle'),
    ]

    for start, end in connections:
        ax.plot([landmarks[start][0], landmarks[end][0]],
                [landmarks[start][1], landmarks[end][1]],
                'k-', linewidth=2, alpha=0.5)

    # Draw landmarks
    for name, (x, y, color, idx) in landmarks.items():
        circle = plt.Circle((x, y), 0.25, facecolor=color, edgecolor='black', linewidth=1.5)
        ax.add_patch(circle)
        ax.text(x, y, str(idx), ha='center', va='center', fontsize=7, color='white', fontweight='bold')

    # Measurement annotations
    measurements = [
        ('Elbow Angle', (1, 7.5), (3, 7.5), '#e74c3c'),
        ('Trunk Lean', (5, 7.5), (5, 9), '#2c3e50'),
        ('Knee Angle', (7.5, 4), (6, 4), '#f39c12'),
        ('Step Length', (3.8, 1.5), (6.2, 1.5), '#1abc9c'),
    ]

    ax.text(0.5, 5.5, 'Key Measurements:', fontsize=12, fontweight='bold')
    y_offset = 5
    for name, _, _, color in measurements:
        ax.add_patch(plt.Circle((0.8, y_offset), 0.15, facecolor=color))
        ax.text(1.1, y_offset, name, fontsize=10, va='center')
        y_offset -= 0.5

    # Angle illustration for elbow
    ax.annotate('', xy=(3, 7.5), xytext=(2.5, 6),
               arrowprops=dict(arrowstyle='-', color='#e74c3c', lw=2))
    ax.annotate('', xy=(3, 7.5), xytext=(4, 9),
               arrowprops=dict(arrowstyle='-', color='#e74c3c', lw=2))
    ax.text(2.2, 7.8, 'θ', fontsize=14, color='#e74c3c', fontweight='bold')

    # Formula box
    formula_box = mpatches.FancyBboxPatch((6.5, 5), 3, 2.5, boxstyle="round,pad=0.1",
                                           facecolor='#f8f9fa', edgecolor='gray', linewidth=1)
    ax.add_patch(formula_box)
    ax.text(8, 7.2, 'Angle Calculation:', fontsize=10, fontweight='bold', ha='center')
    ax.text(8, 6.6, 'θ = arccos(a·b / |a||b|)', fontsize=9, ha='center', family='monospace')
    ax.text(8, 6.1, 'where a, b are vectors', fontsize=8, ha='center', style='italic')
    ax.text(8, 5.5, 'from joint to adjacent joints', fontsize=8, ha='center', style='italic')

    plt.savefig(os.path.join(OUTPUT_DIR, 'mediapipe_landmarks.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("Created: mediapipe_landmarks.png")


if __name__ == '__main__':
    print("Generating CrutchGuard Algorithm Visualizations...")
    print("=" * 50)

    create_knn_visualization()
    create_hybrid_recommender_flow()
    create_angle_evaluation_chart()
    create_one_euro_filter_visualization()
    create_gait_phase_visualization()
    create_mediapipe_landmarks_diagram()

    print("=" * 50)
    print(f"All visualizations saved to: {OUTPUT_DIR}")

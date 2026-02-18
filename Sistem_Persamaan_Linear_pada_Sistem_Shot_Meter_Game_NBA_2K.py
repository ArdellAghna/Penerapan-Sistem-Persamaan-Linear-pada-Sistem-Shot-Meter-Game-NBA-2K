import numpy as np

class SPLSolver:
    def __init__(self):
        # Format: [jarak, rating, fatigue, defense, success_probability]
        self.data = np.array([
            # LeBron James
            [0.20, 0.94, 0.20, 0.25, 0.85],
            [0.60, 0.75, 0.50, 0.50, 0.65],
            [1.00, 0.80, 0.80, 0.75, 0.45],
            
            # Stephen Curry
            [0.20, 0.89, 0.20, 0.25, 0.90],
            [0.60, 0.97, 0.50, 0.50, 0.75],
            [1.00, 1.00, 0.80, 0.75, 0.60],
            
            # James Harden
            [0.20, 0.74, 0.20, 0.25, 0.87],
            [0.60, 0.89, 0.50, 0.50, 0.57],
            [1.00, 0.81, 0.80, 0.75, 0.47],
        ])
        self.coefficients = None

    def hitung_koefisien(self):
        print("a₁j + a₂s + a₃f + a₄p = P")
        print("\nEquations:")
    
        A = self.data[:, :4]
        b = self.data[:, 4]
        for i, row in enumerate(self.data):
            print(f"({row[0]:.3f})a₁ + ({row[1]:.3f})a₂ + ({row[2]:.3f})a₃ + ({row[3]:.3f})a₄ = {row[4]:.3f}")
        self.coefficients = np.linalg.lstsq(A, b, rcond=None)[0] 

        print("\nCoefficients:")
        print(f"a₁ (jarak)     = {self.coefficients[0]:.3f}")
        print(f"a₂ (rating)    = {self.coefficients[1]:.3f}")
        print(f"a₃ (fatigue)   = {self.coefficients[2]:.3f}")
        print(f"a₄ (defense)   = {self.coefficients[3]:.3f}")
        return self.coefficients

class ShotMeter:
    def __init__(self, coefficients):
        self.coefficients = coefficients
        self.base_window = 150  # Base timing window dalam ms
        
    def hitung_matriks(self, distance, rating, fatigue, defense):
        # Normalisasi input
        jarak = distance / 25.0
        kecapean = fatigue / 100.0
        pertahanan = defense / 100.0
        
        params = np.array([
            jarak,
            rating,
            (1 - kecapean),
            (1 - pertahanan)
        ])
        
        # raw probability
        raw_prob = np.dot(params, self.coefficients)
        
        # Normalisasi ke range 0-1
        probability = max(0.1, min(0.95, raw_prob))
        
        base_timing = self.base_window * probability
        fatigue_factor = 1 - (kecapean * 0.3)
        defense_factor = 1 - (pertahanan * 0.3)
        timing_ms = base_timing * fatigue_factor * defense_factor
        release_zone_ms = timing_ms * 0.2
    
        return probability, timing_ms, release_zone_ms

def main():
    # Solve SPL
    spl_solver = SPLSolver()
    coefficients = spl_solver.hitung_koefisien()
    
    print("\n" + "="*50)
    
    # Create shot meter
    shot_meter = ShotMeter(coefficients)
    
    # Player data
    players = {
        'LeBron James': {'rating': 0.80},
        'Stephen Curry': {'rating': 1.00},
        'James Harden': {'rating': 0.81}
    }
    
    print("\nShot Meter Analysis")
    print("="*50)
    
    # Test scenarios
    jarak = [5, 15, 25]
    fatigue_levels = [20, 50, 80]
    defense_levels = [25, 50, 75]
    
    for name, data in players.items():
        print(f"\n{name}")
        print("-" * 40)
        
        for distance in jarak:
            print(f"\nDistance: {distance}ft")
            print("-" * 20)
            
            for fatigue in fatigue_levels:
                for defense in defense_levels:
                    prob, timing, release_zone = shot_meter.hitung_matriks(
                        distance=distance,
                        rating=data['rating'],
                        fatigue=fatigue,
                        defense=defense
                    )
                    
                    print(f"Fatigue: {fatigue:>3d}% | Defense: {defense:>3d}% | "
                          f"Success: {prob:>6.1%} | Timing Window: {timing:>5.1f}ms | "
                          f"Release Zone: {release_zone:>5.1f}ms")

if __name__ == "__main__":
    main()
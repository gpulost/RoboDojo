import unittest
from robodojo_runtime.candidate_observation import candidate_observation_due

class CandidateObservationScheduleTest(unittest.TestCase):
    def test_default_retains_all_observation_points(self):
        for n in (1, 9, 200, 201):
            actual = [i for i in range(n) if candidate_observation_due(i,n,1)]
            self.assertEqual(actual, list(range(0,n,5)))

    def test_opt_in_keeps_first_and_last_including_partial_group(self):
        self.assertEqual([i for i in range(200) if candidate_observation_due(i,200,40)], [0,195])
        self.assertEqual([i for i in range(202) if candidate_observation_due(i,202,40)], [0,200])
        self.assertEqual([i for i in range(1) if candidate_observation_due(i,1,40)], [0])
        with self.assertRaises(ValueError): candidate_observation_due(0,200,0)

if __name__ == '__main__': unittest.main()

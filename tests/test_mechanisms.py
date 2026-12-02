import random
import unittest

from voynich import mechanisms as M

SHAPE = [[8] * 20 for _ in range(6)]


class FingerprintTests(unittest.TestCase):
    def test_near_is_one_edit(self):
        self.assertTrue(M.near('daiin', 'daiin'))
        self.assertTrue(M.near('daiin', 'dain'))
        self.assertTrue(M.near('daiin', 'dairn'))
        self.assertTrue(M.near('aiin', 'daiin'))
        self.assertFalse(M.near('daiin', 'okal'))
        self.assertFalse(M.near('daiin', 'dar'))

    def test_pour_keeps_order_and_shape(self):
        tokens = [str(i) for i in range(M.size(SHAPE) + 5)]
        pages = M.pour(tokens, SHAPE)
        self.assertEqual(M.shape_of(pages), SHAPE)
        self.assertEqual([w for p in pages for l in p for w in l], tokens[:M.size(SHAPE)])
        with self.assertRaises(ValueError):
            M.pour(tokens[:10], SHAPE)

    def test_order_information_sees_a_fixed_sequence_and_not_its_shuffle(self):
        cycle = [f'w{i}' for i in range(37)]
        tokens = [cycle[i % 37] for i in range(M.size(SHAPE))]
        self.assertGreater(M.order_information(M.pour(tokens, SHAPE)), 1.)
        shuffled = random.Random(0).sample(tokens, len(tokens))
        self.assertLess(abs(M.order_information(M.pour(shuffled, SHAPE))), .2)

    def test_line_position_gain_sees_edge_words(self):
        rng = random.Random(1)
        words = [f'w{i}' for i in range(30)]
        pages = [[['first'] + [rng.choice(words) for _ in range(6)] + ['last'] for _ in range(20)] for _ in range(6)]
        first, last = M.line_position_gain(pages)
        self.assertGreater(first, 2.); self.assertGreater(last, 2.)

    def test_copy_locality_orders_adjacent_page_other(self):
        pages, _ = M.self_citation(SHAPE, random.Random(3))
        adjacent, same, other = M.copy_locality(pages)
        self.assertGreater(adjacent, other)

    def test_near_hapax_counts_single_variants_of_common_forms(self):
        tokens = ['daiin'] * 6 + ['dain'] + ['okal'] * 2
        share, types = M.near_hapax(tokens)
        self.assertAlmostEqual(share, 1 / 9)
        self.assertAlmostEqual(types, 1 / 3)


class GeneratorTests(unittest.TestCase):
    def test_generators_fill_the_shape_and_repeat_with_the_seed(self):
        for name in ('self_citation', 'grille'):
            a, _ = M.simulate(name, SHAPE, 5)
            b, _ = M.simulate(name, SHAPE, 5)
            c, _ = M.simulate(name, SHAPE, 6)
            self.assertEqual(M.shape_of(a), SHAPE)
            self.assertEqual(a, b)
            self.assertNotEqual(a, c)
            self.assertTrue(all(w for p in a for l in p for w in l))

    def test_natural_reads_sentences_in_order(self):
        sentences = dict(latin=['a b c', 'd e'] * 600)
        pages, params = M.natural(SHAPE, random.Random(0), sentences)
        flat = [w for p in pages for l in p for w in l]
        self.assertEqual(params['language'], 'latin')
        self.assertEqual(M.shape_of(pages), SHAPE)
        self.assertIn(' '.join(flat[:5]), ('a b c d e', 'd e a b c'))


if __name__ == '__main__':
    unittest.main()

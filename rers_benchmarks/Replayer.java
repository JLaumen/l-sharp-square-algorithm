import java.util.Arrays;

/**
 * Tests words on a RERS system as a black box: every test starts a new instance of the system and gives it the inputs
 * of the word. The state of the system is never read, stored or restored.
 *
 * <p>Usage: {@code java Replayer <class> <comma-separated inputs>}. The numbers stand for words: 0 is the empty word,
 * and every legal extension that is found gets a new number.
 */
public class Replayer extends SystemRunner {
    // Per word, the word without its last input, and that input.
    private int[] previous = new int[1024];
    private int[] lastInput = new int[1024];
    private int words = 1;

    private Replayer(String[] arguments) throws ReflectiveOperationException {
        super(arguments);
    }

    @Override
    protected Object prepare(int number) throws ReflectiveOperationException {
        int length = 0;
        for (int word = number; word != 0; word = previous[word]) ++length;
        int[] word = new int[length];
        for (int prefix = number; prefix != 0; prefix = previous[prefix]) word[--length] = lastInput[prefix];
        Object system = constructor.newInstance();
        for (int input : word) calculateOutput.invoke(system, inputs[input]);
        return system;
    }

    @Override
    protected int target(int number, int input) {
        if (words == previous.length) {
            previous = Arrays.copyOf(previous, 2 * words);
            lastInput = Arrays.copyOf(lastInput, 2 * words);
        }
        previous[words] = number;
        lastInput[words] = input;
        return words++;
    }

    public static void main(String[] arguments) throws Exception {
        new Replayer(arguments).answerRequests();
    }
}

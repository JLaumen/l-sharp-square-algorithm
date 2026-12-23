import java.io.BufferedReader;
import java.io.ByteArrayOutputStream;
import java.io.InputStreamReader;
import java.io.PrintStream;
import java.lang.reflect.Constructor;
import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Method;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * Tests words on a RERS system as a black box: every test starts a new instance of the system and gives it the inputs
 * of the word. The state of the system is never read, stored or restored.
 *
 * <p>Usage and output are those of {@link Explorer}, but the numbers stand for words instead of states. 0 is the empty
 * word, and every legal extension that is found gets a new number.
 */
public class Replayer {
    private static final int BUG = -1;

    private final Constructor<?> constructor;
    private final Method calculateOutput;
    private final String[] inputs;
    private final ByteArrayOutputStream systemOutput = new ByteArrayOutputStream();
    private final List<int[]> words = new ArrayList<>();  // As input indices.

    private Replayer(String className, String[] inputs) throws ReflectiveOperationException {
        this.inputs = inputs;
        Class<?> systemClass = Class.forName(className);
        constructor = systemClass.getDeclaredConstructor();
        constructor.setAccessible(true);
        calculateOutput = systemClass.getDeclaredMethod("calculateOutput", String.class);
        calculateOutput.setAccessible(true);
        words.add(new int[0]);
        System.setOut(new PrintStream(systemOutput, true));
    }

    private String successors(int number) throws ReflectiveOperationException {
        int[] word = words.get(number);
        StringBuilder line = new StringBuilder();
        for (int input = 0; input < inputs.length; ++input) {
            Object system = constructor.newInstance();
            for (int previous : word) calculateOutput.invoke(system, inputs[previous]);
            systemOutput.reset();
            try {
                calculateOutput.invoke(system, inputs[input]);
            } catch (InvocationTargetException exception) {
                if (exception.getCause() instanceof IllegalArgumentException) continue;  // Illegal input.
                throw exception;
            }
            // Errors.java prints this for the bug of the benchmark only.
            boolean bug = systemOutput.size() > 0 && systemOutput.toString().lines().anyMatch("error"::equals);
            line.append(input).append(':').append(bug ? BUG : words.size()).append(' ');
            if (bug) continue;
            int[] extension = Arrays.copyOf(word, word.length + 1);
            extension[word.length] = input;
            words.add(extension);
        }
        return line.toString();
    }

    public static void main(String[] arguments) throws Exception {
        PrintStream answers = new PrintStream(System.out, false);
        BufferedReader requests = new BufferedReader(new InputStreamReader(System.in));
        Replayer replayer = new Replayer(arguments[0], arguments[1].split(","));
        for (String request; (request = requests.readLine()) != null;) {
            for (String word : request.split(" ")) answers.println(replayer.successors(Integer.parseInt(word)));
            answers.flush();
        }
    }
}

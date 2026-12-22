import java.io.BufferedReader;
import java.io.ByteArrayOutputStream;
import java.io.InputStreamReader;
import java.io.PrintStream;
import java.lang.reflect.Constructor;
import java.lang.reflect.Field;
import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Method;
import java.nio.IntBuffer;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;

/**
 * Executes single steps of a RERS system, like the main method of its class, but without a new process per step.
 *
 * <p>Usage: {@code java Explorer <class> <comma-separated inputs>}. States are numbered in the order in which they are
 * found; 0 is the initial one. For every line with state numbers on the standard input, the program prints one line per
 * state with its legal inputs as {@code <input index>:<target state>}, where the target is -1 if the bug is reached.
 *
 * <p>As in getFieldValues and setFieldValues of the systems, a state consists of all fields of type int, String and
 * int[]. Copying the fields directly is much faster than converting them to a string and back. It is equivalent, as the
 * systems replace arrays, but never modify them.
 */
public class Explorer {
    private static final int BUG = -1;

    private final Object system;
    private final Method calculateOutput;
    private final String[] inputs;
    private final ByteArrayOutputStream systemOutput = new ByteArrayOutputStream();

    private final List<Field> fields = new ArrayList<>();
    // The strings and arrays that occur as field values, and their numbers by content and by identity.
    private final List<Object> objects = new ArrayList<>();
    private final Map<Object, Integer> objectNumbers = new HashMap<>();
    private final Map<Object, Integer> objectIdentities = new IdentityHashMap<>();

    private final int[] initialValues;
    // A state is stored as the index and value of all fields that differ from the initial state.
    private final List<int[]> states = new ArrayList<>();
    private final Map<IntBuffer, Integer> stateNumbers = new HashMap<>();

    private Explorer(String className, String[] inputs) throws ReflectiveOperationException {
        this.inputs = inputs;
        Class<?> systemClass = Class.forName(className);
        Constructor<?> constructor = systemClass.getDeclaredConstructor();
        constructor.setAccessible(true);
        system = constructor.newInstance();
        calculateOutput = systemClass.getDeclaredMethod("calculateOutput", String.class);
        calculateOutput.setAccessible(true);
        for (Field field : systemClass.getDeclaredFields()) {
            Class<?> type = field.getType();
            if (type != int.class && type != String.class && type != int[].class) continue;
            field.setAccessible(true);
            fields.add(field);
        }
        initialValues = currentValues();
        numberOfCurrentState();
        System.setOut(new PrintStream(systemOutput, true));
    }

    private int numberOfObject(Object object) {
        Integer known = objectIdentities.get(object);
        if (known != null) return known;
        Object content = object instanceof int[] ? IntBuffer.wrap((int[]) object) : object;
        int number = objectNumbers.computeIfAbsent(content, key -> {
            objects.add(object);
            return objects.size() - 1;
        });
        objectIdentities.put(object, number);
        return number;
    }

    /** The values of the fields, with numbers for strings and arrays. */
    private int[] currentValues() throws IllegalAccessException {
        int[] values = new int[fields.size()];
        for (int i = 0; i < values.length; ++i) {
            Field field = fields.get(i);
            values[i] = field.getType() == int.class ? field.getInt(system) : numberOfObject(field.get(system));
        }
        return values;
    }

    private int numberOfCurrentState() throws IllegalAccessException {
        int[] values = currentValues();
        int[] state = new int[2 * values.length];
        int length = 0;
        for (int i = 0; i < values.length; ++i) {
            if (values[i] == initialValues[i]) continue;
            state[length++] = i;
            state[length++] = values[i];
        }
        state = Arrays.copyOf(state, length);
        Integer known = stateNumbers.putIfAbsent(IntBuffer.wrap(state), states.size());
        if (known != null) return known;
        states.add(state);
        return states.size() - 1;
    }

    private void restore(int number) throws IllegalAccessException {
        int[] state = states.get(number);
        for (int i = 0, next = 0; i < initialValues.length; ++i) {
            boolean differs = next < state.length && state[next] == i;
            int value = differs ? state[next + 1] : initialValues[i];
            if (differs) next += 2;
            Field field = fields.get(i);
            if (field.getType() == int.class) field.setInt(system, value);
            else field.set(system, objects.get(value));
        }
    }

    private String successors(int state) throws ReflectiveOperationException {
        StringBuilder line = new StringBuilder();
        for (int input = 0; input < inputs.length; ++input) {
            restore(state);
            systemOutput.reset();
            try {
                calculateOutput.invoke(system, inputs[input]);
            } catch (InvocationTargetException exception) {
                if (exception.getCause() instanceof IllegalArgumentException) continue;  // Illegal input.
                throw exception;
            }
            // Errors.java prints this for the bug of the benchmark only.
            boolean bug = systemOutput.size() > 0 && systemOutput.toString().lines().anyMatch("error"::equals);
            line.append(input).append(':').append(bug ? BUG : numberOfCurrentState()).append(' ');
        }
        return line.toString();
    }

    public static void main(String[] arguments) throws Exception {
        PrintStream answers = new PrintStream(System.out, false);
        BufferedReader requests = new BufferedReader(new InputStreamReader(System.in));
        Explorer explorer = new Explorer(arguments[0], arguments[1].split(","));
        for (String request; (request = requests.readLine()) != null;) {
            for (String state : request.split(" ")) answers.println(explorer.successors(Integer.parseInt(state)));
            answers.flush();
        }
    }
}
